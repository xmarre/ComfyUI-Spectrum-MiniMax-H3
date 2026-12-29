# Spectrum MiniMax H3 v0.2.31

This patch restores native ER-SDE acceleration on recent ComfyUI revisions and reduces unnecessary memory transfers during forecasting. Existing workflows keep their sampler settings and defaults.

## Sampler compatibility

- **Native ER-SDE (#140)** supports both reviewed implementations, including ComfyUI's earlier release of the stage-three temporary. Unknown implementations still fall back to native sampling. Noise tracking and solver equations are unchanged.
- **BlockSparseAttention (#139)** logs the first policy reset that discards active history on schedules of up to 20 outer steps with degree 4 or higher. The README explains the fit minimum and gives two starting configurations for short schedules. History checks and scheduling rules remain in effect.

## Forecasting and memory

- **Exact holds (#125, contributed by @Konohamaru04)** copy a single selected anchor directly when the data types match. Weighted forecasts and type conversions retain FP32 accumulation. Direct copies preserve signed zero.
- **Streamed FinalLayer (#125)** keeps a 16 MiB hidden workspace budget by default. Set `SPECTRUM_H3_FORECAST_HEAD_CHUNK_MIB` to 32, 64 or 128 before startup to test larger slabs. Larger values can increase peak VRAM. A matched GPU timing and media comparison remains outstanding.
- **VRAM history (#138)** assembles forecasts on the model GPU when it holds the history. This avoids copying retained anchors to the CPU for each forecast. Allow room for one additional target feature. CPU and GPU arithmetic can round differently. System RAM remains the default.
- **Actual evaluations (#136)** release private capture callbacks on return or error so their tensors can be reclaimed without waiting for cyclic garbage collection.
- **Model-aware INT8 profiling (#137)** reads only the needed rotation groups from supported tensor-wise INT8 weights, including ConvRot. Other layouts keep the existing fallback.

---

# Spectrum MiniMax H3 v0.2.30

v0.2.30 restores Spectrum's native MiniMax H3 forecast-output compatibility with recent ComfyUI revisions. This release contains the three post-v0.2.29 changes (#126, #127, #129); the underlying forecaster, sampling equations and forecast scheduling are unchanged.

## Native packed-layout compatibility (PR #126)

- ComfyUI's `PackedLayout` constructor changed: newer revisions no longer accept `frame_count`, whereas older supported versions still expose it.
- On a missing or stale cached layout, Spectrum now passes `frame_count` only when the native constructor accepts it. Matching cached layouts are reused unchanged.
- Regression tests in PR #127 cover both constructor contracts, rebuilds after geometry changes, and native packed-position parity.

## Native PDD projection compatibility (PR #129; issue #128)

- ComfyUI added a new `FinalLayer.forward(..., sigma, sample_sigmas, grids)` interface. Previously supported cores use either `(..., sigma, sample_sigmas, shifts)` or the original four-argument interface.
- Spectrum now recognizes those three specific native interfaces. For the `grids` interface it calls the installed ComfyUI `pdd_grid` function with the native head count and current video/audio flow shifts, then reuses the resulting grids within each forecast projection.
- PDD head selection, weighted projection and native row-wise modulation remain owned by ComfyUI's FinalLayer. Unknown and ambiguous native PDD contracts remain errors instead of silently dropping required schedule metadata.
- The regression suite compares native monolithic and Spectrum slab-streamed projections with scalar and per-token selectors, including multi-head PDD; this release adds six-head coverage.

## Tests and release safety

- PR #127 also corrects six existing nested `pytest.approx` assertions that previously raised `TypeError` on the compatibility matrix; pair-by-pair comparison preserves length, order and numerical tolerance.
- The CI matrix includes historical MiniMax H3 cores, the upstream PDD-grid change from ComfyUI PR #17655 and a pinned newer ComfyUI revision. GitHub Actions validates the native head fixtures and all regular CPU tests.
- Registry publication is gated behind a successful post-merge `main` test run and GitHub release creation. Manual registry republishing remains available for operational recovery.

## Scope and limits

- These tests establish source/constructor compatibility and native CPU numerical equivalence. They **do not** establish successful GPU generation, quality parity, throughput, or interoperability with every third-party optimizer on the reporter's stack.
- H3-Optimizations versions still exposing only `shifts` in a patched FinalLayer do not themselves implement ComfyUI's new `grids` interface. Compatibility of those specific combinations must be established separately before enabling those patches; this release does not claim to update third-party code.
- The release targets MiniMax H3 **audio-video** models. New MiniMax-H3-Image support in upstream ComfyUI is not a Spectrum feature of this release.

No changes to sampler equations, replay semantics, external-patch safety policy, or forecast scheduling are intended.

---

# Spectrum MiniMax H3 v0.2.29

v0.2.29 restores Spectrum forecasting with compatible ComfyUI Core BlockSparseAttention, Flow and Untwist runtime revisions without relying on fixed whole-file source hashes. It also strengthens numerical-history identity and preserves the narrow cold-to-primed calibration carry contract.

## Runtime compatibility across source revisions

- Recognize the installed Core BSA H3 replacement and attention closures by their block/index ownership, shared patch, configured routes, layout, conditioning identity and actual-call receipts.
- Treat whole-file source digests as diagnostic and identity information rather than an allowlist that disables ordinary forecasts whenever upstream changes unrelated source.
- Track live function code, defaults, numerical helper bindings, calibration ownership and execution identity, so relevant runtime changes invalidate incompatible forecast history.
- Recognize Flow's attention and mixed-grid wrappers and Untwist preprocessing using the installed runtime structure rather than pinned source revisions.
- Detect whether the installed Flow forwarding helper propagates mixed layout, retaining the legacy carrier-layout behavior when appropriate.
- Keep missing, ambiguous or stacked replacement chains, unknown wrapper structures, invalid routes and rejected actual-call receipts on the safe actual-evaluation path.

## Cold-to-primed safety

- Limit the optional adjacent cold-to-primed history carry to an active calibration/dispatch recipe whose live code semantics match an immutable reference compiled for the running Python version.
- Require the exact post-cold calibration tensor owners and bytewise contents, including inference-mode tensors with no version counters, before carrying history across the transition.
- When calibration logic or tensor state differs, execute the primed call normally and rebuild safe history from accepted actual calls; do not globally disable forecasting for a compatible BSA revision.
- Treat optional proof snapshot/comparison CUDA allocation failures as failed carry proofs without discarding the accepted actual evaluation. Debug preflight includes `cold_carry_compatible`.

## Verification and release scope

- The PR #121 implementation passed all ten hosted compatibility test jobs, including live-code/source integrity coverage.
- Focused tests against ComfyUI 0.38.0, comfy-kitchen 0.2.35 and comfy-aimdo 0.5.5 passed (124 focused checks); combined PR #117/#121 compatibility testing reported 178 passed and 2 CUDA skips. Both tested ComfyUI Patcher overlay orders produced the same resulting file tree.
- PR #121 is independent of the still-unreleased RES4LYF sampler work in PR #117; no RES4LYF sampler features are included here.
- GPU-side decoded H3 audio/video equivalence, broad upstream-source compatibility and the CUDA cost of calibration byte comparisons are not established by the hosted CPU test matrix. A user-reported successful production run is qualitative validation, not a benchmark or compatibility guarantee.

Existing sampler equations, forecast schedules, PECE/SEEDS/SA-Solver policies and non-BSA fallback behavior are not intentionally changed.

---

# Unreleased — RES4LYF named samplers (PR #117, awaiting GPU validation)

## Named RES4LYF RES samplers

Adds Spectrum support for RES4LYF beta `res_2m`, `res_3m`, `res_2s`,
`res_3s`, `res_5s`, `res_6s` and their `*_ode` variants. Support uses native
APIs and live stochastic-state checks rather than a source-revision whitelist.
The generic `rk_beta`
sampler remains native-only.

ODE forecasting follows native stage topology and recurrence refreshes. SDE
forecast results use bounded causal denoised-space output from exact H3 anchors;
native RES4LYF owns noise generation, stream scaling and solver updates. Startup,
the final outer interval and unreviewed paths retain exact execution. Offline
smoothing replay is disabled for these wrappers.

The SDE bridge checks stochastic input ownership and the live noise-sampler
implementation, including callable inventory, built-in binding descriptors,
code and defaults. Mid-run changes discard affected forecasts, retry the same
call exactly and disable subsequent forecasting. Input changes detected on
an exact call also disable forecasting immediately while retaining its result.

Debug RMS diagnostics preserve float64 native noise increments and accumulate
lower-precision inputs in float32. Enabling debug logging does not narrow the
native swap result or change solver outputs.

CPU regressions cover tracked native equivalence for all six SDE wrappers,
including shifted AV noise and RES4LYF 1.2.0 packed AV noise on ComfyUI 0.38.0.
Accelerated H3 speech/video quality remains
unvalidated. Follow [RES4LYF GPU validation](docs/RES4LYF_GPU_VALIDATION.md)
before treating this path as accepted for production media.

---

# Spectrum MiniMax H3 v0.2.28

v0.2.28 fixes reviewed-source auditing on Windows checkouts whose Git text conversion materializes Python files with CRLF line endings.

## Windows CRLF source-audit fix

Spectrum pins canonical Git blob hashes for reviewed compatibility sources. The previous `_hash_git_blob()` implementation hashed raw working-tree bytes instead. With `core.autocrlf=true`, Git can check out the same reviewed Python source with CRLF while its canonical repository blob remains LF, causing the source gate to report `source_unreviewed`.

For Core BlockSparseAttention this made backend ownership unprovable, so the backend-history safety gate conservatively promoted forecast decisions to actual H3 transformer evaluations. A reviewed Windows checkout could therefore run all-actual even though `git diff` was clean.

The audited hash path now normalizes only CRLF pairs to LF before constructing the Git blob payload. This matches Git's text normalization for the reported checkout case while keeping substantive source changes fail-closed. The raw working-tree size is still checked before normalization, lone CR bytes are not normalized, and non-line-ending source modifications still produce a different digest.

Because Core BSA, Flow attention/Mixed-Grid, Untwist preprocessing, loader checks and diagnostics all consume the shared source-blob helper, the fix applies consistently across those reviewed-source gates rather than special-casing one adapter.

Regression coverage reproduces a CRLF working-tree copy, verifies that it hashes to the same canonical Git blob identity as LF source, and separately verifies that an actual source-content change still fails the digest comparison.

Sampler equations, Spectrum scheduling, backend receipt semantics, BSA route ownership, cold-to-primed history recovery, Flow/Untwist behavior and fallback policy are otherwise unchanged.

---

# Spectrum MiniMax H3 v0.2.27

v0.2.27 combines the unreleased Core BlockSparseAttention forecast-recovery work from PR #106 with PR #107's forecast streaming and CUDA target-lifetime fix. The release restores the reviewed Mixed-Grid production schedule while substantially reducing Spectrum's forecast-head VRAM pressure.

## Streamed H3 forecast projection and retained-target VRAM fix

PR #107, contributed by @Pizzawookiee, removes two independent sources of excessive CUDA memory use.

Spectrum can now keep a predicted H3 hidden state in system RAM and stream it through the audited MiniMax H3 FinalLayer using bounded reusable CUDA workspaces instead of materializing the complete forecast hidden representation on the GPU.

- The default forecast-head workspace budget is 16 MiB.
- Audio and video rows are projected independently while preserving the native packed layout and timestep selectors.
- State-conditioned residual reconstruction uses the same bounded strategy instead of reintroducing a full hidden-sized CUDA allocation.
- Native FinalLayer streaming is accepted only when the current bound method matches the reviewed MiniMax H3 implementation.
- H3-Optimizations is accepted only through its reviewed source/marker contract, including cube-order selector/state remapping and output restoration.
- Unknown or foreign FinalLayer patches keep the historical one-shot monolithic projection path instead of being slab-called under an unproven contract.

A separate actual-step lifetime bug is also fixed. The final hidden target view is now retained on CUDA only while an active residual probe actually needs it, and the reference is cleared after comparison and on executor failure. Ordinary actual steps therefore no longer pin successive full final-hidden storages through the callback closure.

### Measured memory and timing

The contributor supplied matched 0.1 MP / 15 s / 20-step CUDA comparisons for both stock/native token order and H3-Optimizations sparse/cube order.

| Path | Incremental forecast-head CUDA peak | Whole-run wall time |
| --- | ---: | ---: |
| Stock/native | 253.78 -> 84.44 MiB (**-66.7%**) | 435.28 -> 448.14 s (**+3.0%**) |
| H3-Optimizations cube order | 253.68 -> 84.43 MiB (**-66.7%**) | 315.85 -> 309.37 s (**-2.1%**) |

The streamed FinalLayer itself is materially slower in that small benchmark (roughly 6-7x forecast-head latency), so this release does **not** claim a forecast-head speedup. The observed benefit is lower CUDA memory pressure; whole-workflow timing in the supplied matched runs remained approximately flat.

Both post-change runs completed the expected 20/20 logical calls as **11 actual / 9 forecast / 0 fallbacks**. Decoded-output comparisons were also supplied (stock PSNR 21.38 dB / SSIM 0.709; cube-order PSNR 20.48 dB / SSIM 0.733). These are real-media quality checks, not strict numerical or bitwise parity claims.

## Core BlockSparseAttention forecast recovery

PR #106 adds a fail-closed Spectrum contract for reviewed ComfyUI core `BlockSparseAttention`, including Flow Mixed-Grid execution, and recovers forecasts that were previously lost at the audited `h3_chunked_sparse_cold -> h3_chunked_sparse_primed` transition.

The carry is intentionally narrow. Spectrum retains history across that transition only when the predecessor/current calls are adjacent in the same run and the reviewed BSA owner, source, patch generation, sequence layout, UUIDs, numerical identity and exact calibration tensor ownership all remain proven. Dense-to-sparse, reverse transitions, changed owners/layout/settings/source and every unproven route still reset to an actual H3 evaluation.

The scheduler also gains a transactional deferred one-point bootstrap entitlement for ordinary degree-1 runs when `bootstrap_first_forecast` is enabled. The entitlement can survive exact-prefix/backend-veto steps but is consumed only by a successfully finalized forecast; state-conditioned residual, separate-stage history and offline replay remain excluded.

Real production validation on the RTX PRO 6000 Blackwell stack with VDN, DiffAid, Untwist, core BSA, Spectrum, Continuum and Progressive Mixed-Grid Flow reached:

```text
sampler_logical_calls       18
transformer_actual_nfe      14
spectrum_forecast_calls      4

low:    8 actual / 2 forecast
high:   4 actual / 2 forecast
probe:  2 actual / 0 forecast
```

Compared with the safe 17-actual / 1-forecast control, the later Mixed-Grid sampler measured **179.745 s -> 132.611 s (-26.2%)**, and the Mixed-Grid high stage measured **82.362 s -> 51.141 s (-37.9%)**. Controlled visual inspection found no apparent quality degradation and no clear winner between the safe control and recovered 14A/4F output.

## Compatibility and validation

- PR #106's final implementation was validated across the full 10-job matrix and by real SM120 production execution.
- PR #107's final head passed the full CI matrix after review, and the squash-merged `main` commit `27d178d3e9b22cdabd3b48fec4d9f13f617cc62e` subsequently passed push run #672 across the repository test workflow.
- The #107 rebase preserves the existing #106 BSA/backend-history ordering and actual-execution receipt completion contract.
- Regression coverage now includes streamed-vs-monolithic row/selector behavior, H3-Optimizations cube-order restoration, state-conditioned reconstruction/fallback, bounded sanitization, source gating, unknown-wrapper one-shot behavior, core-BSA ownership/history proofs and cold-to-primed recovery.
- CUDA out-of-memory remains a hard resource failure; unsupported or unproven external contracts continue to fail closed to actual execution rather than silently weakening the safety boundary.

Existing sampler equations, PECE/SEEDS/SA-Solver ownership, Continuum prefix semantics, external-patch exactness rules, generic correction, offline replay policy and the v0.2.26 numerical-backend history contract remain unchanged outside the specific BSA-recovery and H3 forecast-memory paths above.

---

# Spectrum MiniMax H3 v0.2.26

v0.2.26 adds a provider-generic numerical-attention history contract so Spectrum can keep forecasts only across backend routes whose next-call identity and actual execution receipts are provably compatible. The contract was then validated in the released ComfyUI-Sol-H3 v0.1.0 production stack.

## Numerical backend history and receipts

Spectrum now consumes `attention_backend_history_v1` providers before a model call and `attention_backend_receipts_v1` after actual execution.

- A provider preflight callback returns a stable hashable identity for the next numerical route, or `None` when it cannot prove that route.
- Actual providers append hashable receipts and qualify them through `accept_receipts(...)` before Spectrum retains the resulting H3 anchor as forecast-safe.
- Policy or receipt transitions clear incompatible forecaster/controller evidence, invalidate incompatible offline state and require a fresh actual anchor.
- Provider removal is also a numerical transition rather than silently inheriting the old backend history.
- Same-step conflicting receipts are executed but are not retained as one mixed numerical anchor.
- Backend identity participates in rollback snapshots, and a late receipt reset discards residual-probe evidence belonging to the previous numerical backend.

This is intentionally provider-generic. Spectrum does not contain a Sol-H3, Untwist, Diff-Aid or Flow allowlist; each producer has to prove its own routing semantics.

## Fail-closed metadata behavior

Backend-history callbacks are metadata/qualification hooks rather than transformer computation. A failing preflight callback or failing `accept_receipts(...)` therefore makes the affected call actual-only instead of aborting the sampling run. CUDA out-of-memory remains a hard resource failure and is propagated.

The first provider identity can be established without invalidating an otherwise empty history/archive only before backend-dependent evidence exists. A provider appearing later, provider removal, or a genuine policy/receipt change retains the full conservative reset path.

Core Block Sparse Attention still has no predictive backend-history contract and therefore remains actual-only under this mechanism.

## Sol-H3 production validation

The primary integration is released as [ComfyUI-Sol-H3 v0.1.0](https://github.com/xmarre/ComfyUI-Sol-H3/releases/tag/v0.1.0). On the production RTX PRO 6000 Blackwell stack with VDN, Untwist, Diff-Aid and Flow, the final schedule was:

```text
sampler_logical_calls       18
transformer_actual_nfe      14
spectrum_forecast_calls      4

low:    8 actual / 2 forecast
high:   4 actual / 2 forecast
probe:  2 actual / 0 forecast
```

The matched Sol-bypassed control uses `13 actual + 5 forecast`. The one additional Sol-enabled actual is the intentional first low-stage `dense -> sol` numerical-backend transition and remains a safety anchor rather than being hidden by the history contract.

The same production run confirmed direct VDN API-v3 and Flow mixed-grid routing with 1:1 requested/kernel Q-row accounting and zero square-Q expansion. This release makes no large Sol-Attn speed claim from whole-workflow timing: those runs differ in actual-NFE count, sparse routing/content and cache state, so the backend-history result is the restored, correctly qualified forecast schedule rather than an uncontrolled percentage comparison.

## Validation

- PR #104 remains one implementation commit on top of v0.2.25 main before release metadata is applied.
- Its reviewed matrix passed all nine ComfyUI/Python lanes, including the current Comfy Compiler/Aimdo lane.
- CodeRabbit's substantive findings were fixed and resolved: provider metadata failures are actual-only rather than fatal, and initial provider registration no longer destroys an empty offline capture.
- The released Sol-H3 native-interop suite exercises Spectrum with Sol-H3, VDN, Untwist, Diff-Aid and Flow.
- Final real SM120 production execution established the 18 logical / 14 actual / 4 forecast schedule above.

Existing sampler equations, PECE/SEEDS/SA-Solver ownership, Continuum prefix semantics, external-patch exactness rules, generic correction, offline replay policy and the v0.2.25 Comfy Compiler compatibility boundary are unchanged outside numerical-backend history qualification.

---

Previous release notes through v0.2.25 are preserved verbatim in `docs/RELEASE_NOTES_v0.2.25_AND_EARLIER.md`.
