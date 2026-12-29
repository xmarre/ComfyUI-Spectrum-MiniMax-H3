import gc
import weakref
from contextlib import nullcontext
from types import SimpleNamespace

import pytest
import torch

from comfyui_spectrum_h3 import bsa_transition_probe, minimax_h3


@pytest.mark.parametrize("cancel", [True, False])
def test_actual_does_not_need_cyclic_gc(monkeypatch, cancel):
    monkeypatch.setattr(
        bsa_transition_probe, "actual_scope", lambda *args: nullcontext()
    )
    monkeypatch.setattr(bsa_transition_probe, "hidden", lambda *args: None)
    inner = SimpleNamespace(blocks=[object()])
    layout = SimpleNamespace(seq_len=2, segments=[(0, 1, "audio"), (1, 2, "video")])
    runtime = SimpleNamespace(
        active_state_conditioned_residual=False,
        stats=SimpleNamespace(backend_history_resets=0),
        observe_actual=lambda *args: None,
    )
    key = ("double_block", 0)

    def previous(args, extra):
        return args

    options = {"patches_replace": {"dit": {key: previous}}}

    def execute(x, timestep, context, local, **kwargs):
        capture = local["patches_replace"]["dit"][key]
        if cancel:
            raise InterruptedError
        return capture({"img": torch.ones(2, 1)}, {})

    def invoke():
        video = torch.zeros(1)
        ref = weakref.ref(video)
        try:
            minimax_h3._execute_actual(
                execute,
                inner,
                runtime,
                1,
                0,
                0,
                layout,
                [video, None],
                None,
                None,
                options,
                {},
                {},
            )
        except InterruptedError:
            assert cancel
        else:
            assert not cancel
        return ref

    enabled = gc.isenabled()
    gc.disable()
    try:
        assert invoke()() is None
        assert options["patches_replace"]["dit"][key] is previous
    finally:
        if enabled:
            gc.enable()
