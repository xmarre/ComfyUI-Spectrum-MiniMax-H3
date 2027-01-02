import pytest
import torch

from comfyui_spectrum_h3.backend_history import BackendHistory, observe, prepare
from comfyui_spectrum_h3.config import SpectrumH3Config
from comfyui_spectrum_h3.runtime import SpectrumH3Runtime


class Policy:
    def __init__(
        self,
        identity="dense",
        safe=True,
        *,
        preflight_error=None,
        receipt_error=None,
    ):
        self.identity = identity
        self.safe = safe
        self.preflight_error = preflight_error
        self.receipt_error = receipt_error

    def __call__(self, **kw):
        if self.preflight_error is not None:
            raise self.preflight_error
        return self.identity if self.safe else None

    def accept_receipts(self, receipts):
        if self.receipt_error is not None:
            raise self.receipt_error
        return all(item[2] != "fallback" for item in receipts)


def runtime():
    config = SpectrumH3Config(
        degree=1,
        max_history=4,
        warmup_steps=2,
        tail_actual_steps=0,
        window_size=2,
        bootstrap_first_forecast=False,
        offline_smoothing_replay=False,
    )
    r = SpectrumH3Runtime(config)
    r.start_run(torch.linspace(1, 0, 10), "euler", supported_sampler=True)
    return r


def call(r, policy, t, receipt="dense", want_actual=None):
    decision = r.begin_step(torch.tensor([t]))
    run, step = decision["run_id"], decision["step_id"]
    options, pending = prepare(
        r,
        run,
        step,
        {} if policy is None else {"attention_backend_history_v1": {"test": policy}},
        None,
        None,
    )
    idx, actual = r.begin_model_call(
        run,
        step,
        topology=(
            ("video", (1, 24, 2, 4, 4)),
            ("audio", (1, 32, 2, 8)),
            ("hidden", 4),
            ("target_audio_rows", 1),
            ("target_video_rows", 2),
        ),
        labels=((0, "positive"),),
        expected_shape=(1, 3, 4),
    )
    if want_actual is not None:
        assert actual is want_actual
    if actual:
        options["attention_backend_receipts_v1"].append(("test", 0, receipt))
        observe(r, run, step, options, pending)
        r.observe_actual(run, step, idx, torch.ones(1, 3, 4) * t)
    else:
        assert (
            r.predict(
                run,
                step,
                idx,
                device=torch.device("cpu"),
                dtype=torch.float32,
            )
            is not None
        )
    r.finalize_step(run, step)
    return actual


def test_dense_sol_fallback_and_resume_partition_history():
    r = runtime()
    p = Policy()
    call(r, p, 1.0, want_actual=True)
    call(r, p, 0.9, want_actual=True)
    call(r, p, 0.8, want_actual=False)
    p.identity = "sol"
    call(r, p, 0.7, receipt="sol", want_actual=True)
    assert r.forecaster.history_length == 1
    assert not r.stats.disabled
    call(r, p, 0.6, receipt="sol", want_actual=True)
    # An observed per-call fallback cannot pollute preceding SOL anchors.
    r._required_actual_refreshes = 1
    call(r, p, 0.5, receipt="fallback", want_actual=True)
    assert r.forecaster.history_length == 1
    call(r, p, 0.4, receipt="sol", want_actual=True)
    assert r.forecaster.history_length == 1
    assert r.stats.backend_history_resets >= 3


def test_opaque_provider_and_core_bsa_execute_without_run_disable():
    r = runtime()
    p = Policy(safe=False)
    for t in (1.0, 0.9, 0.8, 0.7):
        call(r, p, t, want_actual=True)
    assert not r.stats.disabled
    decision = r.begin_step(torch.tensor([0.6]))
    _options, pending = prepare(
        r,
        decision["run_id"],
        decision["step_id"],
        {"callbacks": {"on_prepare_state": {"block_sparse_attention": []}}},
        None,
        None,
    )
    assert pending is not None
    assert r._step.mode == "actual"
    assert not r.stats.disabled


def test_provider_callback_failures_are_actual_only_without_disabling_run():
    r = runtime()
    call(
        r,
        Policy(preflight_error=RuntimeError("preflight failed")),
        1.0,
        want_actual=True,
    )
    assert not r._backend_history.forecast_safe
    assert not r.stats.disabled
    call(
        r,
        Policy(receipt_error=RuntimeError("receipt failed")),
        0.9,
        want_actual=True,
    )
    assert not r._backend_history.forecast_safe
    assert not r.stats.disabled


def test_provider_callback_oom_still_propagates():
    r = runtime()
    decision = r.begin_step(torch.tensor([1.0]))
    with pytest.raises(torch.cuda.OutOfMemoryError):
        prepare(
            r,
            decision["run_id"],
            decision["step_id"],
            {
                "attention_backend_history_v1": {
                    "test": Policy(
                        preflight_error=torch.cuda.OutOfMemoryError("preflight oom")
                    )
                }
            },
            None,
            None,
        )

    r = runtime()
    decision = r.begin_step(torch.tensor([1.0]))
    run, step = decision["run_id"], decision["step_id"]
    options, pending = prepare(
        r,
        run,
        step,
        {
            "attention_backend_history_v1": {
                "test": Policy(
                    receipt_error=torch.cuda.OutOfMemoryError("receipt oom")
                )
            }
        },
        None,
        None,
    )
    options["attention_backend_receipts_v1"].append(("test", 0, "dense"))
    with pytest.raises(torch.cuda.OutOfMemoryError):
        observe(r, run, step, options, pending)


def test_backend_identity_is_run_scoped_and_rollback_restored():
    r = runtime()
    call(r, Policy(), 1.0)
    snapshot = r.create_rollback_snapshot()
    call(r, Policy("sol"), 0.9, receipt="sol")
    r.restore_rollback_snapshot(snapshot)
    assert r._backend_history.policy == (("test", "dense"),)
    r.end_run(r.active_run_id)
    r.start_run(torch.linspace(1, 0, 10), "euler", supported_sampler=True)
    assert r._backend_history == BackendHistory()


def test_history_reset_clears_every_stage_bank():
    r = runtime()
    from comfyui_spectrum_h3.forecast import HistoryWeightForecaster

    bank = HistoryWeightForecaster(
        degree=1,
        ridge_lambda=0.01,
        max_history=4,
        history_storage="system_ram",
    )
    r._stage_forecasters[1] = bank
    call(r, Policy("dense"), 1.0, receipt="dense")
    call(r, Policy("sol"), 0.9, receipt="sol")
    assert bank.history_length == 0


def test_same_step_mixed_receipts_are_executed_but_not_archived():
    r = runtime()
    p = Policy("sol")
    decision = r.begin_step(torch.tensor([1.0]))
    run, step = decision["run_id"], decision["step_id"]
    for branch, route in enumerate(("sol", "fallback")):
        options, pending = prepare(
            r,
            run,
            step,
            {"attention_backend_history_v1": {"test": p}},
            None,
            None,
        )
        idx, actual = r.begin_model_call(
            run,
            step,
            topology=("native",),
            labels=((branch, str(branch)),),
            expected_shape=(1, 3, 4),
        )
        assert actual
        options["attention_backend_receipts_v1"].append(("test", 0, route))
        observe(r, run, step, options, pending)
        r.observe_actual(run, step, idx, torch.ones(1, 3, 4))
    assert not r._step.retain_history
    assert not r._step.actual_records
    r.finalize_step(run, step)
    assert r.forecaster.history_length == 0
    assert r.stats.actual_transformer_calls == 2
    assert not r.stats.disabled


def test_initial_backend_identity_preserves_empty_offline_archive_then_transition_invalidates():
    r = runtime()
    r.begin_offline_capture(total_steps=9, sampler_name="euler")
    p = Policy("sol")
    call(r, p, 1.0, receipt="sol", want_actual=True)
    assert r._offline_archive.valid
    assert r.stats.backend_history_resets == 0
    p.identity = "dense"
    call(r, p, 0.9, receipt="dense", want_actual=True)
    assert not r._offline_archive.valid
    assert r.stats.backend_history_resets >= 1
    assert not r.stats.disabled


def test_removed_provider_does_not_reuse_sparse_anchors():
    r = runtime()
    call(r, Policy("sol"), 1.0, receipt="sol", want_actual=True)
    decision = r.begin_step(torch.tensor([0.9]))
    prepare(r, decision["run_id"], decision["step_id"], {}, None, None)
    assert r.forecaster.history_length == 0
    assert r._step.mode == "actual"
    assert not r.stats.disabled


@pytest.mark.parametrize(
    "degree,warmup,window,edges,actuals,hint",
    [
        (4, 5, 2.0, (), 13, False),
        (4, 5, 2.0, (5, 19), 15, True),
        (4, 5, 2.0, (5, 6, 19), 16, True),
        (4, 4, 2.0, (5, 6, 19), 16, True),
        (2, 3, 2.5, (4, 5, 19), 13, False),
    ],
)
def test_short_res_backend_refill(caplog, degree, warmup, window, edges, actuals, hint):
    r = SpectrumH3Runtime(SpectrumH3Config(
        degree=degree,
        warmup_steps=warmup,
        window_size=window,
        bootstrap_first_forecast=False,
        offline_smoothing_replay=False,
    ))
    sigmas = torch.linspace(1, 0, 21)
    r.start_run(
        sigmas, "sample_res_multistep", supported_sampler=True,
        min_actual_steps_after_forecast=1, max_consecutive_forecasts=1,
    )
    caplog.set_level("INFO", logger="comfyui_spectrum_h3.runtime")
    policy = Policy()
    modes = []
    for index, sigma in enumerate(sigmas[:-1]):
        if index in edges:
            policy.identity = f"route-{index}"
        modes.append(call(r, policy, float(sigma), receipt=policy.identity))
        if index in edges:
            assert modes[-1]
            assert r.forecaster.history_length == 1
    assert sum(modes) == actuals
    assert r.stats.backend_history_resets == len(edges)
    messages = [m for m in caplog.messages if "compatible actual points" in m]
    assert len(messages) == int(hint)
    if hint:
        assert "outer step 6/20 discarded 5" in messages[0]
        assert "Degree 4 needs 5" in messages[0]


def test_backend_refill_hint_is_scoped_to_short_runs(caplog):
    r = SpectrumH3Runtime(SpectrumH3Config(
        degree=4, warmup_steps=5, bootstrap_first_forecast=False,
        offline_smoothing_replay=False,
    ))
    caplog.set_level("INFO", logger="comfyui_spectrum_h3.runtime")
    for steps in (21, 20, 20):
        caplog.clear()
        run = r.start_run(torch.linspace(1, 0, steps + 1), "euler", supported_sampler=True)
        call(r, Policy("dense"), 1.0)
        call(r, Policy("sparse"), 0.9, receipt="sparse")
        assert ("compatible actual points" in caplog.text) == (steps == 20)
        r.end_run(run)


def test_opaque_policy_keeps_schedule_without_archiving_targets(monkeypatch):
    legacy, compact = runtime(), runtime()
    monkeypatch.setattr(legacy, "skip_opaque_storage", lambda *args: None)
    policy = Policy(safe=False)
    for index in range(6):
        for r in (legacy, compact):
            call(r, policy, 1.0 - 0.1 * index, want_actual=True)
        assert compact.stats.current_window == legacy.stats.current_window
        assert compact._backend_history.opaque_points == legacy.forecaster.history_length
        assert compact.prediction_history_tensor_bytes == 0
        assert legacy.prediction_history_tensor_bytes > 0
    policy.safe = True
    for t, expected in ((0.4, True), (0.3, True), (0.2, False)):
        for r in (legacy, compact):
            call(r, policy, t, want_actual=expected)
        assert compact._backend_history.opaque_points == 0
        assert compact.prediction_history_tensor_bytes == legacy.prediction_history_tensor_bytes


def test_rejected_receipt_with_known_policy_still_archives():
    r = runtime()
    call(r, Policy(), 1.0, receipt="fallback", want_actual=True)
    assert r.prediction_history_tensor_bytes == 48


def test_opaque_rollback_and_cancellation():
    r = runtime()
    p = Policy(safe=False)
    call(r, p, 1.0, want_actual=True)
    snapshot = r.create_rollback_snapshot()
    call(r, p, 0.9, want_actual=True)
    assert r._backend_history.opaque_points == 2
    r.restore_rollback_snapshot(snapshot)
    assert r._backend_history.opaque_points == 1
    decision = r.begin_step(torch.tensor([0.9]))
    run, step = decision["run_id"], decision["step_id"]
    prepare(r, run, step, {"attention_backend_history_v1": {"test": p}}, None, None)
    r.abort_step(run, step)
    assert r._backend_history.opaque_points == 1
    call(r, p, 0.9, want_actual=True)
    assert r._backend_history.opaque_points == 2


def test_offline_capture_keeps_opaque_values():
    r = runtime()
    r.begin_offline_capture(total_steps=9, sampler_name="euler")
    call(r, Policy(safe=False), 1.0, want_actual=True)
    assert r.prediction_history_tensor_bytes == 48
    assert len(r._offline_archive.anchors) == 1


@pytest.mark.parametrize("rows", [1, 100294, 110128, 198826, 218320, 400000])
def test_opaque_state_residual_needs_no_target_storage(rows):
    r = runtime()
    r.end_run(r.active_run_id)
    r.start_run(torch.linspace(1, 0, 10), "sa_solver", supported_sampler=True,
                state_conditioned_residual=True)
    decision = r.begin_step(torch.tensor([1.0]))
    run, step = decision["run_id"], decision["step_id"]
    assert r.active_state_conditioned_residual
    options, pending = prepare(
        r, run, step, {"attention_backend_history_v1": {"test": Policy(safe=False)}}, None, None
    )
    assert not r.active_state_conditioned_residual
    target = torch.tensor(1.0, dtype=torch.bfloat16).expand(1, rows, 5376)
    idx, actual = r.begin_model_call(run, step, topology=(rows,), labels=("video",),
                                    expected_shape=tuple(target.shape))
    assert actual
    observe(r, run, step, options, pending)
    r.observe_actual(run, step, idx, target)
    assert r._step.actual_records[0].feature.is_meta
    r.finalize_step(run, step)
    assert r.prediction_history_tensor_bytes == 0
    assert r.stats.actual_transformer_calls == 1
    assert r._history_labels == ("video",)
    assert target[0, 0, 0].item() == 1.0


@pytest.mark.parametrize("recovery", [False, True])
@pytest.mark.parametrize("route", ["core_bsa_unreported", "provider_removed"])
def test_missing_backend_route_uses_metadata_until_policy_changes(monkeypatch, recovery, route):
    from comfyui_spectrum_h3 import backend_history as history
    from comfyui_spectrum_h3 import core_bsa_forecast_recovery as recovery_module

    r = runtime()
    call(r, Policy(), 1.0, want_actual=True)
    if recovery:
        monkeypatch.setitem(call.__globals__, "prepare", recovery_module._prepare)
    if route == "core_bsa_unreported":
        monkeypatch.setattr(history, "_preflight", lambda *args: ((route, "unknown"), False, None))
    call(r, None, 0.9, want_actual=True)
    assert r._backend_history.policy[0] == route
    assert r.prediction_history_tensor_bytes == 0
    assert r._backend_history.opaque_points == 1
    assert not history.permanently_actual({}, (route,), False, object())


@pytest.mark.parametrize("solver", ["euler", "sa_solver"])
@pytest.mark.parametrize("cold", [False, True])
def test_opaque_bootstrap_and_rejected_first_receipt(monkeypatch, solver, cold):
    from comfyui_spectrum_h3.core_bsa_forecast_recovery import _can_defer_bootstrap

    def start():
        r = SpectrumH3Runtime(SpectrumH3Config(
            degree=1, warmup_steps=1, bootstrap_first_forecast=True,
            offline_smoothing_replay=False, tail_actual_steps=0,
        ))
        r.start_run(torch.linspace(1, 0, 10), solver, supported_sampler=True,
                    state_conditioned_residual=solver == "sa_solver")
        r._core_bsa_bootstrap_entitlement_unused = True
        return r

    legacy, compact = start(), start()
    monkeypatch.setattr(legacy, "skip_opaque_storage", lambda *args: None)
    decisions = []
    for r in (legacy, compact):
        def begin(*args, original=r.begin_step, owner=r, **kwargs):
            result = original(*args, **kwargs)
            decisions.append((result["actual"], result["reason"], _can_defer_bootstrap(owner, result)))
            return result
        monkeypatch.setattr(r, "begin_step", begin)
    for index in range(5):
        known = cold and index == 0
        for r in (legacy, compact):
            call(r, Policy(safe=known), 1.0 - 0.1 * index,
                 receipt="fallback" if known else "opaque", want_actual=True)
        assert decisions[-1] == decisions[-2]
        assert compact.stats.current_window == legacy.stats.current_window
        assert compact.prediction_history_tensor_bytes == (48 if known else 0)
        if not known:
            assert compact._backend_history.opaque_points == legacy.forecaster.history_length
            assert compact._backend_history.opaque_last_step == index
    if cold and solver == "euler":
        assert decisions[4][:2] == (False, "deferred one-point bootstrap forecast")


def _single_pass(mode, tail, steps=6):
    from test_model_aware import _profile

    from comfyui_spectrum_h3.model_aware import ProfileLookup

    r = SpectrumH3Runtime(SpectrumH3Config(
        history_storage="vram", model_aware_mode=mode, tail_actual_steps=tail,
        offline_smoothing_replay=False, bootstrap_first_forecast=True,
    ))
    r.set_model_profile(ProfileLookup(_profile(), False, 0.0))
    r.start_run(torch.linspace(1, 0, steps + 1), "euler", supported_sampler=True)
    return r


@pytest.mark.parametrize("mode", ["schedule", "schedule_confidence", "full"])
@pytest.mark.parametrize("tail", [0, 1, 2])
@pytest.mark.parametrize("steps", [6, 10])
def test_model_aware_opaque_history_ends_before_last_possible_consumer(mode, tail, steps):
    r = _single_pass(mode, tail, steps)
    for i in range(steps):
        call(r, Policy(safe=i == 0), 1 - i / steps, receipt="fallback", want_actual=True)
        if i >= steps - tail - 2:
            assert r.prediction_history_tensor_bytes == 0
        else:
            assert r.prediction_history_tensor_bytes == 48 * max(1, i)
    assert r.stats.terminal_history_releases == 1
    assert r.stats.terminal_history_released_bytes == 48 * (steps - tail - 3)
    assert r.stats.actual_transformer_calls == steps
    assert not r.stats.model_aware_failures


def test_recoverable_receipt_can_still_forecast_before_tail():
    r = _single_pass("schedule", 1)
    p = Policy()
    for i in range(3):
        call(r, p, 1 - i / 6, receipt="fallback", want_actual=True)
    call(r, p, 0.5, want_actual=True)
    assert r.prediction_history_tensor_bytes == 48
    assert not r.stats.terminal_history_releases
    call(r, p, 0.33, want_actual=False)
    call(r, p, 0.16, want_actual=True)


def test_model_aware_opaque_policy_change_requires_actual_before_tail():
    r = _single_pass("full", 1)
    for i in range(4):
        call(r, Policy(safe=False), 1 - i / 6, want_actual=True)
    assert r.prediction_history_tensor_bytes == 0
    call(r, Policy(), 0.33, want_actual=True)
    call(r, Policy(), 0.16, want_actual=True)
    assert not r.stats.disabled


def test_terminal_release_restores_rollback_snapshot():
    r = _single_pass("full", 1)
    p = Policy(safe=False)
    for i in range(3):
        call(r, p, 1 - i / 6, want_actual=True)
    snapshot = r.create_rollback_snapshot()
    call(r, p, 0.5, want_actual=True)
    assert r.prediction_history_tensor_bytes == 0
    r.restore_rollback_snapshot(snapshot)
    assert r.prediction_history_tensor_bytes == 144
    assert r._backend_history.opaque_points == 0
    call(r, p, 0.5, want_actual=True)
    assert r.prediction_history_tensor_bytes == 0


def test_terminal_release_does_not_spend_a_recoverable_forecast():
    r = _single_pass("schedule", 0)
    for i in range(4):
        call(r, Policy(), 1 - i / 6, receipt="fallback", want_actual=True)
    call(r, Policy(), 0.33, want_actual=True)
    assert r.prediction_history_tensor_bytes == 48
    call(r, Policy(), 0.16, want_actual=False)


def test_terminal_release_excludes_replay_archive():
    r = _single_pass("full", 1)
    r.begin_offline_capture(total_steps=6, sampler_name="euler")
    for i in range(6):
        call(r, Policy(safe=False), 1 - i / 6, want_actual=True)
    assert not r.stats.terminal_history_releases
    assert len(r._offline_archive.anchors) == 6


@pytest.mark.parametrize("mode", ["off", "schedule", "schedule_confidence", "full"])
@pytest.mark.parametrize("steps", [6, 10])
def test_predictable_final_tail_releases_before_forward(monkeypatch, mode, steps):
    r = _single_pass(mode, 1, steps)
    reference = _single_pass(mode, 1, steps)
    monkeypatch.setattr(reference, "_release_terminal_history", lambda *args, **kw: None)
    policy = Policy()
    for i in range(steps - 1):
        t = 1 - i / steps
        assert call(r, policy, t) == call(reference, policy, t)
        assert r.prediction_history_tensor_bytes == reference.prediction_history_tensor_bytes
    retained = r.prediction_history_tensor_bytes
    assert retained > 0
    assert not r.stats.terminal_history_releases
    original = r.begin_model_call

    def checked(*args, **kwargs):
        assert r.prediction_history_tensor_bytes == 0
        return original(*args, **kwargs)

    monkeypatch.setattr(r, "begin_model_call", checked)
    call(reference, policy, 1 / steps, want_actual=True)
    call(r, policy, 1 / steps, want_actual=True)
    assert r.prediction_history_tensor_bytes == 0
    assert r.stats.terminal_history_releases == 1
    assert r.stats.terminal_history_released_bytes == retained
    assert r.stats.actual_transformer_calls == reference.stats.actual_transformer_calls


def test_predictable_endpoint_without_tail_keeps_history():
    r = _single_pass("full", 0)
    for i in range(6):
        call(r, Policy(), 1 - i / 6)
    assert not r.stats.terminal_history_releases
    assert r.prediction_history_tensor_bytes > 0


def _sa_solver(options, steps, mode="full", state=False):
    from types import SimpleNamespace

    from test_model_aware import _profile

    from comfyui_spectrum_h3.model_aware import ProfileLookup
    from comfyui_spectrum_h3.sampling import _sa_solver_call_topology

    sigmas = torch.linspace(1, 0, steps + 1)
    sampler = SimpleNamespace(
        sampler_function=SimpleNamespace(__name__="sample_sa_solver"), extra_options=options,
    )
    topology = _sa_solver_call_topology(sampler, sigmas)
    pece = len(topology) > steps
    r = SpectrumH3Runtime(SpectrumH3Config(
        history_storage="vram", model_aware_mode=mode, tail_actual_steps=1,
        offline_smoothing_replay=False, bootstrap_first_forecast=True,
    ))
    r.set_model_profile(ProfileLookup(_profile(), False, 0.0))
    r.start_run(
        sigmas, "sa_solver", supported_sampler=True, expected_model_calls=len(topology),
        logical_call_topology=topology, stage_count=2 if pece else 1,
        state_conditioned_residual=state or pece,
        separate_stage_histories=False if pece else None,
        history_stage_indices=(0, 1) if pece else None,
        tail_actual_stage_indices=(1,) if pece else None,
        model_aware_can_force_actual=not (state or pece),
    )
    return r, topology


@pytest.mark.parametrize("mode", ["off", "full"])
@pytest.mark.parametrize("state", [False, True])
@pytest.mark.parametrize("safe", [False, True])
def test_single_evaluation_sa_solver_releases_terminal_history(monkeypatch, mode, state, safe):
    steps = 6
    r, topology = _sa_solver({}, steps, mode, state)
    reference, _ = _sa_solver({}, steps, mode, state)
    assert len(topology) == steps
    monkeypatch.setattr(reference, "_release_terminal_history", lambda *args, **kw: None)
    for i in range(steps - 1):
        for owner in (r, reference):
            # A rejected receipt under a recoverable identity still stores anchors.
            call(owner, Policy(), 1 - i / steps, receipt="dense" if safe else "fallback")
    assert reference.prediction_history_tensor_bytes > 0
    original = r.begin_model_call

    def checked(*args, **kwargs):
        assert r.prediction_history_tensor_bytes == 0
        return original(*args, **kwargs)

    monkeypatch.setattr(r, "begin_model_call", checked)
    for owner in (r, reference):
        call(owner, Policy(), 1 / steps, receipt="dense" if safe else "fallback", want_actual=True)
    assert r.prediction_history_tensor_bytes == 0
    assert r.stats.terminal_history_releases == 1
    assert r.stats.actual_transformer_calls == reference.stats.actual_transformer_calls
    assert r.stats.forecast_model_calls == reference.stats.forecast_model_calls


def test_active_pece_keeps_its_multistage_history():
    r, topology = _sa_solver({"use_pece": True}, 4)
    assert len(topology) == 7
    for descriptor in topology:
        call(r, Policy(), 1 - descriptor.outer_step / 4)
    assert not r.stats.terminal_history_releases
    assert r.prediction_history_tensor_bytes > 0
