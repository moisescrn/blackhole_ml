# MEMORY.md — Black Hole Machine Learning

Project memory across sessions. Maximum 50-70 lines.

## Current State
- Spec `001-ForwardModel` IMPLEMENTED (forward model: parameters → shadow).
- Spec `002-Data-generation` IMPLEMENTED (9/9 tasks): mixture-prior sampler, Gaussian angle noise, SQLite+`.npy` storage, seeded split, driver.
- `src/knn_shadow/metric.py`: `delta`, `deltaPrime`, `sigma`, `maxSpin`, `outerHorizon`, `validateParameters`, `validateParametersBatch`; constants `R_O_FACTOR=5.0`, `THETA_O=π/2`, `fSinThO`, `fCosThO=0.0` (hardcoded, avoids `cos(π/2)≈6e-17` leak). Small helpers `@njit`.
- `src/knn_shadow/shadow.py`: `shadowBoundary`→`(2nR−2,5)`, `shadowBoundaryBatch`→`(B,2nR−2,5)`; `project=False` returns `(θ,ψ,r_p)`.
- `src/knn_shadow/noise.py`: `applyNoise((N,2nR−2,3), σ, rng)`→`(N,2nR−2,5)` cols `(x,y,θ',ψ',r_p)`; `σ=0` skips the draw but still projects the raw angles.
- `src/knn_shadow/data_generation.py`: `_makeRngs`, `_admissibleMask`, `_nearSpin`, `_safetyNetSpin`, `sampleParameters`, `_parseFailedRows`, `_computeBoundaries`, `splitAssign`, `storeDataset`, `loadDataset`, `_validateConfig`, `generateDataset`.
- 171 tests green; `ruff check .` and `ruff format --check .` clean; no new dependencies.

## Decisions (and Why)
- Mixture prior over spin: `nNear=max(1,round(pNear·N))` near-singular atoms drawn last, uniform remainder; reject-and-resample inadmissible `(m,Q,l,a)`.
- Master seed → `SeedSequence.spawn(3)` → sampler/noise/split child streams; gives bit-for-bit end-to-end reproducibility (FR-15, NFR-1).
- Storage: SQLite (stdlib) table `samples` + single `.npy` float64 `(N,2nR−2,5)` cols `(x,y,θ',ψ',r_p)`; `id`=row index links metadata↔array.
- FR-9 retry: parse `row(s) [...]` from the forward-model `RuntimeError`, resample only failing rows (class-preserving, ≤10 attempts then raise); `_computeBoundaries` returns `(arrParamsFinal, arrAngles)` so the driver stores the parameters actually used (not the pre-retry ones).
- Single-projection flow: `shadowBoundaryBatch(..., project=False)`→`(θ,ψ,r_p)`, then `applyNoise` projects once to `(x,y)`.
- Split: seeded `rng.permutation`, `nTrain=floor(0.8N)`, `nVal=floor(0.1N)`, test=remainder; `N≥10` enforced.
- Overwrite refusal (NFR-5) checked in `generateDataset`/`storeDataset` before sampling; `bOverwrite=True` replaces.
- Physics: `m` free, `(x,y)` scale with `m`; Schwarzschild anchor is the finite-distance circle `sinθ=12√45/100`, NOT `3√3 m`. ψ branches locked: upper `arcsin`, lower `π−arcsin`, endpoints exact `π/2`, `3π/2`.

## Lessons Learned and Mistakes to Avoid
- Do NOT read `PROJECT_DESCRIPTION.md` (outdated); authoritative physics = `docs/physical_framework.md`.
- The forward model once projected `(x,y)` twice (in `shadowBoundary`/`Batch` and again in noise); fixed via the `project=False` flag — keep the single projection in `applyNoise`.
- `3√3 m` is the infinite-distance impact parameter, a different radius; don't use it as the anchor.
- Don't confuse spacetime `ϑ` with celestial-sphere `θ`.
- NUT parameter `l` trips ruff E741; keep the physics name with `# noqa: E741`.
- Small helpers returning scalars blocked broadcasting; return arrays / use `np.asarray` in the inner path.
- Retry resampling must propagate to storage: any function that resamples rows has to return the final arrays, otherwise metadata and shadow drift apart.

## Next Steps
- Step 5 (MCMC baseline) or Step 6 (NN estimator).
- Step 3 forward-model validation (limit tests + geodesic cross-check) still skipped.
