from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

import comfyui_spectrum_h3.minimax_h3 as minimax_h3


def test_forecast_head_budget_keeps_conservative_default():
    mib = 1024 * 1024
    assert minimax_h3._forecast_head_chunk_budget_from_env(None) == 16 * mib
    assert minimax_h3._forecast_head_chunk_budget_from_env("") == 16 * mib


def test_forecast_head_budget_supported_sizes():
    mib = 1024 * 1024
    for value in ("16", "32", "64", "128"):
        assert minimax_h3._forecast_head_chunk_budget_from_env(value) == int(value) * mib


def test_forecast_head_budget_rejects_invalid_values():
    default = 16 * 1024 * 1024
    for value in ("0", "-1", "15", "1024", "abc", "2.0"):
        assert minimax_h3._forecast_head_chunk_budget_from_env(value) == default



@pytest.mark.parametrize("device_name", ["cpu", "cuda"])
@pytest.mark.parametrize("cap", [None, 768])
def test_configured_budget_controls_projection_slabs(monkeypatch, device_name, cap):
    if device_name == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    device = torch.device(device_name)
    hidden, rows = 8192, 1100
    compact = torch.arange(rows, dtype=torch.float32).unsqueeze(1).expand(-1, hidden).contiguous()
    inner = SimpleNamespace(hidden_size=hidden)
    results = []
    for setting, expected in (("16", 512), ("64", 1100)):
        chunk_bytes = minimax_h3._forecast_head_chunk_budget_from_env(setting)
        monkeypatch.setattr(minimax_h3, "_FORECAST_HEAD_CHUNK_BYTES", chunk_bytes)
        limit = min(expected, cap) if cap is not None else expected
        workspace = torch.empty((limit, hidden), device=device)
        counts = []

        def project(inner, module, x, state, video_segment, audio_segment, **kwargs):
            counts.append(x.shape[0])
            return x[:, :2] + 1, x[:0, :2]

        monkeypatch.setattr(minimax_h3, "_final_layer_project", project)
        result = minimax_h3._project_cpu_forecast_stream(
            inner, None, compact, None, global_start=0, stream_rows=rows,
            selector=0, video=True, device=device, chunk_rows_override=cap,
            hidden_workspace=workspace,
        )
        assert counts == [min(limit, rows - i) for i in range(0, rows, limit)]
        torch.testing.assert_close(result.cpu(), compact[:, :2] + 1, rtol=0, atol=0)
        results.append(result.cpu())
    assert torch.equal(*results)


def test_execute_forecast_uses_configured_workspace(monkeypatch):
    if not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    device = torch.device("cuda:0")
    hidden, audio_rows, video_rows = 8192, 3, 1100
    predicted = torch.arange(audio_rows + video_rows, dtype=torch.float32).reshape(1, -1, 1).expand(-1, -1, hidden).contiguous()
    inner = SimpleNamespace(hidden_size=hidden, patch_size=(1, 1, 1),
                            latents_dim=1, audio_patch_proj=None, video_patch_proj=None)
    module = SimpleNamespace(
        unpatchify_video=lambda value, *args: value[:, 0].reshape(1, 1, 1, 1, -1),
        unpack_audio=lambda value: value,
    )
    state = SimpleNamespace(
        layout=SimpleNamespace(segments=((0, audio_rows, "audio"),
                               (audio_rows, audio_rows + video_rows, "video")),
                               seq_len=audio_rows + video_rows),
        audio_timestep_row=0, video_timestep_row=0,
        padded_video_shape=(1, 1, video_rows),
        original_video_shape=(1, 1, video_rows),
    )
    monkeypatch.setattr(minimax_h3, "_native_module", lambda inner: module)
    monkeypatch.setattr(minimax_h3, "_resolve_final_layer_stream_compat",
                        lambda inner, rows: (None, None, False, None))
    video_x = torch.zeros((1, 1, 1, 1, video_rows), device=device)
    audio_x = torch.zeros((audio_rows, 1), device=device)
    original = minimax_h3._project_cpu_forecast_stream
    results = []
    for setting, expected in (("16", 512), ("64", 1100)):
        monkeypatch.setattr(minimax_h3, "_FORECAST_HEAD_CHUNK_BYTES",
                            minimax_h3._forecast_head_chunk_budget_from_env(setting))
        workspace_rows, slabs = [], []

        def stream(*args, **kwargs):
            workspace_rows.append(kwargs["hidden_workspace"].shape[0])
            return original(*args, **kwargs)

        def project(inner, module, x, state, video_segment, audio_segment, **kwargs):
            slabs.append(x.shape[0])
            va, vb, _ = video_segment
            aa, ab, _ = audio_segment
            return x[va:vb, :1].clone(), x[aa:ab, :1].clone()

        monkeypatch.setattr(minimax_h3, "_project_cpu_forecast_stream", stream)
        monkeypatch.setattr(minimax_h3, "_final_layer_project", project)
        result = minimax_h3._execute_forecast(inner, predicted, state, video_x, audio_x)
        assert workspace_rows == [expected, expected]
        assert slabs == [audio_rows] + [min(expected, video_rows - i)
                                       for i in range(0, video_rows, expected)]
        results.append([x.cpu() for x in result])
    for left, right in zip(*results, strict=True):
        torch.testing.assert_close(left, right, rtol=0, atol=0)
