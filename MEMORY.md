# MEMORY.md — Black Hole Machine Learning

Project memory across sessions. Maximum 50-70 lines.

## Current State
- Spec `001-ForwardModel` IMPLEMENTED (forward model: parameters → shadow).
- Spec `002-Data-generation` IMPLEMENTED (9/9 tasks): mixture-prior sampler, Gaussian angle noise, SQLite+`.npy` storage, seeded split, driver.
- Spec `003-Bayesian-baseline` IMPLEMENTED (10/10 tasks): `inference/mcmc.py` with `logPrior`, `logLikelihood`/`logProbability`, `computeNoiselessAngles`, `_initWalkers`, `runChain`, `runMCMC`, `autocorrTime`, `rhat`, `hdi`, `foldedCoverage`, `cornerPlot`, `runBaseline`.
- `src/knn_shadow/metric.py`: `delta`, `deltaPrime`, `sigma`, `maxSpin`, `outerHorizon`, `validateParameters`, `validateParametersBatch`; constants `R_O_FACTOR=5.0`, `THETA_O=π/2`, `fSinThO`, `fCosThO=0.0` (hardcoded, avoids `cos(π/2)≈6e-17` leak). Small helpers `@njit`.
- `src/knn_shadow/shadow.py`: `shadowBoundary`→`(2nR−2,5)`, `shadowBoundaryBatch`→`(B,2nR−2,5)`; `project=False` returns `(θ,ψ,r_p)`.
- `src/knn_shadow/noise.py`: `applyNoise((N,2nR−2,3), σ, rng)`→`(N,2nR−2,5)` cols `(x,y,θ',ψ',r_p)`; `σ=0` skips the draw but still projects the raw angles.
- `src/knn_shadow/data_generation.py`: `_makeRngs`, `_admissibleMask`, `_nearSpin`, `_safetyNetSpin`, `sampleParameters`, `_parseFailedRows`, `_computeBoundaries`, `splitAssign`, `storeDataset`, `loadDataset`, `_validateConfig`, `generateDataset`.
- Spec `004-Neural-estimator` IMPLEMENTED (9/9 tasks): `inference/model.py` (`NeuralEstimator`, `CNNEstimator` optional, `ACTIVATIONS`, `buildModel`) and `inference/train.py` (`flattenXY`, `computeTargets`, `fitNormalization`/`applyNormalization`/`invertNormalization`, `trainModel`, `evaluate`, `writeResults`, `_validateConfig`, `trainEstimator`).
- 271 tests green; new `inference/model.py`, `inference/train.py`, `tests/test_model.py`, `tests/test_train.py` ruff-check/format clean; no new dependency (torch already declared, CPU-only). Pre-existing lint/format deviations remain in spec-003 `inference/mcmc.py`/`tests/test_mcmc.py` and the 004 `plan.md` code block (untouched).

## Decisions (and Why)
- Likelihood in ANGLE space: plain θ residual + circular ψ residual, fixed σ, additive constant dropped (σ fixed → constant only matters for the evidence, out of scope).
- Inference prior: proper flat box over `(Q,a,l)` at fixed `m` (Q∈[−1,1], l∈[−2,2], |a|<a_max), `−∞` for invalid/singular/`Δ(r_O)≤0`; deliberately ≠ the Spec-002 generative prior.
- Row isolation: pre-filter `−∞`-prior rows analytically, then parse the forward-model `RuntimeError` with `_parseFailedRows` (Spec-002 pattern) and retry the survivors; bad rows → `−∞`, chain never aborts.
- Vectorized emcee (`vectorize=True`): batched half-ensemble calls per step (emcee red/blue split), no per-walker loop; the likelihood is vectorized over the `2N_r−2` points.
- R-hat across ≥4 independent runs, each contributing ONE chain = per-step mean of its post-burn-in walkers (walkers of one ensemble are not independent); `runMCMC` rejects `nChains < 4`.
- HDI = sorted narrowest contiguous window (not percentiles): correct for the bimodal/folded marginals; coverage folds `|Q|`, `|l|` and keeps `a` signed (4-fold sign degeneracy at the equator).
- Mixture prior over spin (Spec 002): `nNear=max(1,round(pNear·N))` near-singular atoms drawn last, uniform remainder; reject-and-resample inadmissible `(m,Q,l,a)`.
- Master seed → `SeedSequence.spawn` child streams (sampler/noise/split, and per MCMC chain): bit-for-bit reproducibility.
- Storage: SQLite (stdlib) `samples` table + one `.npy` float64 `(N,2nR−2,5)`; `id`=row index links metadata↔array.
- Single-projection flow: `shadowBoundaryBatch(..., project=False)`→`(θ,ψ,r_p)`, then `applyNoise` projects once to `(x,y)`.
- Spec 004 targets: folded `(|Q/m|, a/m, |l/m|)` (`Q`,`l` signs unidentifiable, `a` signed, `m` never predicted); input flatten `(N,2M)` interleaved `[x0,y0,…]` from `(x,y)` only.
- Spec 004 training: per-parameter train-only z-score (population std, leakage guard) + MSE (mean) + Adam; early stopping strict decrease (`val < best − minDelta`) with best-val weights retained; one seed (`torch.manual_seed` + DataLoader `Generator`).
- Per-run artifacts `{out_dir}/{run_id}/{run_id}.json` + `.pt` (config, dataset identity, normalization stats, loss history, per-param val/test MAE/RMSE); existing run without `overwrite=True` → `FileExistsError` fail-fast.
- No numba in Spec 004: torch loop already tensorized; data prep is one-shot vectorized NumPy (below the "≥3 uses + worth it" bar).

## Lessons Learned and Mistakes to Avoid
- JSON serialization of NumPy arrays needs `.tolist()` (and `allow_nan=False`); constant columns can round to a tiny nonzero std, so `fitNormalization` rejects zero spread too.
- Do NOT read `PROJECT_DESCRIPTION.md` (outdated); authoritative physics = `docs/physical_framework.md`.
- emcee 3.1.6 copies the global `np.random` state in `EnsembleSampler.__init__`; reseed BEFORE construction (never after) for determinism.
- emcee's built-in moves evaluate half the ensemble per step (two `(nW/2,3)` calls, not one `(nW,3)`); count calls accordingly in tests.
- `emcee.autocorr.integrated_time` must receive the ENSEMBLE `(steps, walkers, dims)` (default `has_walkers=True`) for a walker-aware τ; flattening with `has_walkers=False` collapses τ to ≈1 and hides the correlation.
- `cornerPlot` overlays the FOLDED magnitudes `|Q|`/`|l|` and signed `a` as red dashed truth lines on a blue posterior, with a single `fig.suptitle` `TRUE (m,Q,a,l)=(m,|Q|,a,|l|)` and no per-diagonal titles (the earlier ±-folded dual-sign overlay was dropped).
- `shadowBoundaryBatch` raises BOTH `ValueError` (invalid set) and `RuntimeError` (root solve); row isolation parses `row(s) [...]` from either and marks ALL working rows bad if the message is unparseable.
- The forward model once projected `(x,y)` twice (in `shadowBoundary`/`Batch` and again in noise); fixed via `project=False` — keep the single projection in `applyNoise`.
- `3√3 m` is the infinite-distance impact parameter, a different radius; don't use it as the Schwarzschild anchor (that is `sinθ=12√45/100`).
- Don't confuse spacetime `ϑ` with celestial-sphere `θ`; ψ branches are locked (upper `arcsin`, lower `π−arcsin`, endpoints `π/2`, `3π/2`).
- NUT parameter `l` trips ruff E741; keep the physics name with `# noqa: E741`.
- Small helpers returning scalars blocked broadcasting; return arrays / use `np.asarray` in the inner path.
- Retry resampling must propagate to storage: any function that resamples rows has to return the final arrays, otherwise metadata and shadow drift apart.

## Next Steps
- Step 7: comparison/degeneracy analysis (MCMC baseline vs neural estimator); Step 3 forward-model validation still skipped.
