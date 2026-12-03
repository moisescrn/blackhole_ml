# Spec 002 — Data Generation

Status: implemented

## Context and objective

Spec 001 gives us a deterministic, vectorized forward model: given `(m, Q, a, l)` it returns the shadow boundary as an ordered, open sequence of `2·N_r − 2` points, each carrying `(x, y, θ, ψ, r_p)`, and a batch variant returning `(B, 2·N_r − 2, 5)`. Before any inference (MCMC baseline, neural estimator) can be built, we need a **dataset**: many parameter sets drawn from a prior, their noiseless shadows, a noise model applied on top, and everything persisted in a reproducible, queryable way with a deterministic train/validation/test partition.

This spec covers **Step 4 ("Data generation")** in full, i.e. all four of its points:

1. a prior over the parameters together with a reproducible (seeded) sampler;
2. a Gaussian noise model on the sky angles `(θ, ψ)` (optional blur/partial occlusion is explicitly **later** and out of scope here);
3. storage of metadata (parameters, seed, split, noise configuration) in SQLite plus the bulk shadow arrays in `.npy` (no new dependency);
4. a train/validation/test split driven by seed (configurable fractions, default 80/10/10).

The objective is a reproducible, self-describing dataset: the same master seed must reproduce the same parameters, the same shadows, the same noise, and the same split.

## Users

- **The inference pipeline developer**, who will consume the stored dataset to train and evaluate the MCMC baseline and the neural estimator.
- **The physicist / author**, who needs the prior to faithfully cover the physically valid parameter domain (including the near-singular spin regime) and who must trust that the stored data exactly matches what the forward model produces.
- **The data consumer (analyst)**, who needs to reload any sample and recover its exact parameters, split, and noise configuration from metadata alone.

## User stories

- US-1. As the inference pipeline developer, I want to draw a reproducible sample of valid parameter sets from a well-defined prior, so that my training and evaluation runs are exactly repeatable.
- US-2. As the physicist, I want the prior to cover only the physically admissible region of `(m, Q, a, l)` (never the singular `a = 0` or `|a| = a_max`, never an observer inside the horizon), so that every stored shadow is physically meaningful.
- US-3. As the inference pipeline developer, I want Gaussian noise of a configurable strength added to the sky angles, so that I can study how estimator accuracy degrades with noise as it propagates into the plane coordinates.
- US-4. As the data consumer, I want every sample stored together with its metadata (parameters, seed, split, noise level) and a stable identifier linking it to its bulk array, so that I can query, filter, and reload any subset reliably.
- US-5. As the inference pipeline developer, I want a deterministic train/validation/test split controlled by seed, so that leakage between splits is impossible and experiments are comparable.

## Definitions

- **Admissible parameter set.** A set `(m, Q, a, l)` that the forward model accepts: `m > 0`; `a_max² = m² + l² − Q² > 0`; `a² ≤ a_max²`; `a ≠ 0`; `|a| ≠ a_max`; and `Δ(r_O) > 0` with `r_O = 5 m` (the observer lies outside the horizon). Whether `Δ(r_O) > 0` holds depends on all of `m, Q, a, l`, not on `l` alone.
- **Prior.** The distribution from which parameter sets are drawn is a **mixture** over the spin `a`: `m` is log-uniform on `[0.5, 5]`; `Q` is uniform on `[−1, 1]`; `l` is uniform on `[−2, 2]` — where `Q` and `l` are **literal lengths on the same scale as `m`** (not fractions of `m`); and, with `a_max = √(m² + l² − Q²)` computed from the already-drawn `m, Q, l`, the spin is either (with probability `1 − pNear`) `a ~ uniform[−a_max, a_max]`, or (with probability `pNear`, default `0.05`) one of the four near-singular atoms `{−a_max/1000, +a_max/1000, −999·a_max/1000, +999·a_max/1000}` chosen uniformly. Because `Q` and `l` are absolute lengths, `l/m` can reach `4` and `Q/m` can reach `2` for small `m`, so inadmissible draws (`a_max² ≤ 0` or `Δ(r_O) ≤ 0`) **do occur**: any such draw is rejected and resampled until an admissible set is obtained, and a non-negligible rejection rate is expected.
- **Near-singular spin.** The spin values `a = 0` and `|a| = a_max` are numerically singular for the shadow parametrization. The four near-singular values are `−a_max/1000`, `+a_max/1000`, `−999·a_max/1000`, `+999·a_max/1000` (with `a_max` taken from the sample's own `m, Q, l`).
- **m-independence of the sky image.** The plane coordinates `(x, y)` produced by the forward model are dimensionless and independent of `m` (they depend only on `a/m`, `Q/m`, `l/m`); `r_p` is the only returned quantity that scales with `m`. Consequently `m` is not identifiable from the shadow alone; `m` is nevertheless sampled (log-uniform, per the Prior) so that `r_p`-dependent downstream uses remain possible.
- **Sample.** One parameter set `(m, Q, a, l)` together with its computed shadow. A **noiseless sample** is the raw forward-model output; a **noisy sample** is the same boundary after the noise model has been applied.
- **Dataset.** A collection of `N` samples, together with their metadata and a train/validation/test label per sample. The three subsets are **disjoint** and jointly cover the whole dataset.
- **Master seed.** A single integer that seeds the whole pipeline. It feeds `numpy.random.default_rng(seed)` (PCG64), from which three independent child streams are derived via `SeedSequence.spawn(3)` — one each for the parameter sampler, the noise, and the split assignment. The same master seed and configuration must reproduce the same result on every run in the same environment.

## Functional requirements

- FR-1. THE SYSTEM shall define the prior over `(m, Q, a, l)` as a mixture: `m` log-uniform on `[0.5, 5]`; `Q` uniform on `[−1, 1]`; `l` uniform on `[−2, 2]` (with `Q` and `l` as absolute lengths on the scale of `m`); and, with `a_max = √(m² + l² − Q²)` from the drawn `m, Q, l`, the spin `a` is drawn either from `uniform[−a_max, a_max]` with probability `1 − pNear`, or uniformly from the four near-singular atoms `{−a_max/1000, +a_max/1000, −999·a_max/1000, +999·a_max/1000}` with probability `pNear`. IF a drawn set is not admissible (`a_max² ≤ 0` or `Δ(r_O) ≤ 0`), THEN THE SYSTEM shall reject it and resample until an admissible set is obtained; `Δ(r_O) ≤ 0` is rare (≈ 0.001%) and must be verified via a constructed/injected test case.
- FR-2. THE SYSTEM shall provide a sampler that, WHEN given a requested number `N` of samples, draws `N` admissible parameter sets from the prior and returns them as an array of shape `(N, 4)` in the fixed column order `(m, Q, a, l)`.
- FR-3. THE SYSTEM shall derive all randomness from a single integer master seed as follows: the master seed feeds `numpy.random.default_rng(seed)` (PCG64), and three independent child streams are derived via `SeedSequence.spawn(3)` for (a) the parameter sampler, (b) the noise, and (c) the split assignment. WHEN the same master seed and configuration are given, THE SYSTEM shall produce the exact same sequence of parameter sets on every run.
- FR-4. IF a drawn spin is numerically singular, THEN THE SYSTEM shall replace it with the corresponding near-singular value exactly as follows: `a = 0` → `+a_max/1000`; `a = +a_max` → `+999·a_max/1000`; `a = −a_max` → `−999·a_max/1000`. The system shall never produce a parameter set that the forward model would reject. This mapping is a safety net and is verified by direct injection, not by random draws.
- FR-5. THE SYSTEM shall assign a configurable fraction `pNear` (default `0.05`) of the `N` samples a near-singular spin chosen uniformly among the four near-singular values (each using its own sample's `a_max`), using the integer count rule `nNear = max(1, round(pNear · N))` and `nUniform = N − nNear`, so that for every allowed `N` (i.e. large enough that all three split subsets are non-empty) at least one near-singular sample is guaranteed. IF a near-singular sample is rejected as inadmissible, THEN THE SYSTEM shall resample it AS a near-singular sample (redraw `m, Q, l` and pick a near-singular `a` again) until admissible, so that rejection cannot drain the near-singular group.
- FR-6. THE SYSTEM shall add additive, independent, zero-mean Gaussian noise to the sky angles `θ` and `ψ` of each boundary point, using a single dataset-level standard deviation `σ` (in radians). IF `σ < 0`, THEN THE SYSTEM shall raise a `ValueError`; `r_p` shall not be noised.
- FR-7. THE SYSTEM shall recompute the plane coordinates from the noisy angles via the stereographic projection `x = −2·tan(θ/2)·sin ψ`, `y = −2·tan(θ/2)·cos ψ`. The noisy `θ' = θ + ε` shall be stored as-is (un-clamped) and may leave `[0, π/2]`; the noisy `ψ` shall be wrapped into `[0, 2π)` (permitted because `sin`/`cos` are `2π`-periodic and `(x, y)` is unaffected). Downstream consumers shall not assume the stored `θ ∈ [0, π/2]`.
- FR-8. WHEN the same master seed and the same noise configuration are given, THE SYSTEM shall produce identical noisy boundaries (the noise uses its own child stream from FR-3).
- FR-9. IF the batched forward model raises `RuntimeError` for some rows, THEN THE SYSTEM shall resample those rows (up to a bounded retry limit of 10 attempts); IF the retries are exhausted, THEN THE SYSTEM shall raise with a clear message identifying the failing rows.
- FR-10. THE SYSTEM shall store, for every sample, its metadata in a queryable relational store (SQLite): the parameter values `(m, Q, a, l)`, the dataset-level master seed and sample count `N`, the sample's split membership (train/validation/test), the noise configuration `σ`, the sampling configuration `N_r` and `pNear`, and a stable per-sample identifier. The per-sample identifier is the integer row index `i ∈ [0, N)`, which links the metadata row to the corresponding bulk-array slice.
- FR-11. THE SYSTEM shall store the bulk shadow arrays in `.npy` format as a single float64 array of shape `(N, 2·N_r − 2, 5)` with columns `(x, y, θ, ψ, r_p)`, where `θ` and `ψ` are the **noisy** angles, `(x, y)` is the stereographic projection of the noisy angles, and `r_p` is carried verbatim (not noised). The metadata identifier `i` links the metadata row to the array slice `arr[i]`. No separate noiseless array is stored (noiseless mode is simply `σ = 0`).
- FR-12. THE SYSTEM shall partition the dataset into disjoint train/validation/test subsets using a seeded permutation of the `N` indices, with the subset proportions given by a caller-supplied list of three fractions `splitFrac` (default `(0.8, 0.1, 0.1)`, i.e. 80% train / 10% validation / 10% test, summing to 1). The rounding rule is `nTrain = floor(splitFrac[0] · N)`, `nVal = floor(splitFrac[1] · N)`, `nTest = N − nTrain − nVal` (the remainder goes to test). IF the fractions do not sum to 1, any fraction is negative, or `N` is too small for all three subsets to be non-empty, THEN THE SYSTEM shall raise a `ValueError`. Each sample's subset shall be recorded as a per-sample `split` label in the metadata.
- FR-13. THE SYSTEM shall support a noiseless mode (`σ = 0`), in which the noise step is bypassed and the stored `(x, y)` are the forward model's own values verbatim.
- FR-14. THE SYSTEM shall validate the dataset configuration and raise a `ValueError` when `N_r < 3`.
- FR-15. THE SYSTEM shall guarantee that requesting the same master seed twice yields identical data (parameters, shadows, noise, split). Reproducibility is guaranteed bit-for-bit only within the same environment (Python, NumPy, and pseudo-random-generator versions); this scope shall be documented.

## Non-functional requirements

- NFR-1 (Reproducibility). WHEN the same master seed and the same configuration are used, THE SYSTEM shall reproduce the entire dataset (parameters, shadows, noise, split) bit-for-bit across runs in the same environment, via the seed topology of FR-3.
- NFR-2 (Stack simplicity). No new dependency or package shall be introduced. The dataset's own artifacts (the `.npy` bulk arrays and the SQLite database) and the test files are the pipeline's output and are allowed.
- NFR-3 (Minimize Python loops). THE SYSTEM shall compute the `N` boundaries via a single `shadowBoundaryBatch` call (no per-sample Python loop), and shall apply noise vectorized over points and samples.
- NFR-4 (Tests as a gate). The behavior described by FR-1 through FR-15 shall be covered by automated tests, and `uv run pytest` shall pass.
- NFR-5 (Data integrity). WHEN writing a dataset to a path that already exists, THE SYSTEM shall fail with a clear error, unless an explicit overwrite flag is set; the system shall never modify or delete existing user data.

## Edge cases

- **Prior support on invalid regions.** With `Q` and `l` as absolute lengths, a draw can be inadmissible (`a_max² = m² + l² − Q² ≤ 0`, or `Δ(r_O) ≤ 0` for large `|l|/m`). The sampler rejects and resamples such draws (FR-1); a non-negligible rejection rate is expected, and the sampler must still terminate and emit exactly `N` valid sets.
- **Singular spins.** `a = 0` and `|a| = a_max` are never emitted; the exact safety-net mapping is `a = 0 → +a_max/1000`, `a = +a_max → +999·a_max/1000`, `a = −a_max → −999·a_max/1000` (FR-4). Near-singular coverage is additionally guaranteed via `pNear` (FR-5).
- **Horizon bound is not `l`-only.** Whether the observer is outside the horizon (`Δ(r_O) > 0`) depends on all of `m, Q, a, l`; the prior relies on the reject-and-resample of FR-1 rather than on a stated `l`-only bound.
- **Angle noise pushing `θ` out of `[0, π/2]`.** The noisy `θ' = θ + ε` is stored un-clamped and may be negative or exceed `π/2`; the projection uses `θ'` as-is (FR-7). Downstream consumers must not assume `θ ∈ [0, π/2]`.
- **Angle noise pushing `ψ` out of `[0, 2π)`.** Gaussian noise on `ψ` can move it outside `[0, 2π)`; the noisy `ψ` is wrapped back into `[0, 2π)`, which leaves `(x, y)` unchanged because `sin`/`cos` are `2π`-periodic (FR-7).
- **`σ = 0`.** Noiseless mode bypasses the noise step and returns the exact forward-model boundary — the same `(θ, ψ, r_p)` and the same `(x, y)` — with no residual numerical perturbation (FR-13).
- **`σ` domain.** `σ ≥ 0` is required (`σ < 0` raises a `ValueError`, FR-6). `σ` is assumed small (e.g. `≲ 0.3` rad); for very large `σ` the noisy `θ'` can approach `π`, where `tan(θ'/2)` diverges, and the system does not guard against this.
- **Split is mandatory.** The split uses the caller-supplied fractions `splitFrac` (default `(0.8, 0.1, 0.1)`, summing to 1) and raises a `ValueError` when the fractions do not sum to 1, when any fraction is negative, or when `N` is too small for all three subsets to be non-empty (FR-12); there is no degenerate `N = 0` or `N = 1` path — the sampler and storage operate on the full dataset with all three subsets non-empty.
- **`N_r` interaction.** The dataset reuses the forward model's `N_r`; a value `N_r < 3` is invalid and raises a `ValueError` (FR-14), and the stored arrays must always have exactly `2·N_r − 2` points per sample.
- **Duplicate seeds.** Requesting the same master seed twice must yield identical data, not duplicated-but-different data (FR-15).
- **Environment drift.** Reproducibility is guaranteed within the same environment and is not guaranteed to be bit-identical across upgraded dependencies; this is documented rather than worked around (FR-15).
- **Sign degeneracy of `Q`.** `Q` enters the metric only as `Q²`, so `(m, Q, a, l)` and `(m, −Q, a, l)` produce identical shadows. The estimator and any downstream evaluation must be aware of this degeneracy.
- **Broken mirror pairing under noise.** Independent per-point Gaussian noise on the angles breaks the exact mirror pairing of the two shadow branches (upper/lower); this is an expected consequence of the noise model and must not be assumed away downstream.

## Out of scope

- **Blur and partial occlusion.** The optional blur and partial-occlusion corruption modes are explicitly deferred to a later step and are not part of this spec.
- **Inference.** The MCMC baseline and the neural-network estimator (Steps 5-6) consume this dataset but are not specified here.
- **Observer position/inclination as parameters.** The observer remains fixed (`r_O = 5 m`, `ϑ_O = π/2`), as in Spec 001.
- **Validation of the forward model itself** (Step 3: limit tests, geodesic cross-check). This spec trusts Spec 001's output and does not re-validate the physics.
- **Augmentation / dataset versioning infrastructure.** Only what is needed to generate, store, and split one reproducible dataset is in scope.
- **Angle-clamping variant.** Clamping the noisy `θ'` to `[0, π/2]` before the stereographic projection is a possible documented variant of the noise model, but it is not the default behavior specified in FR-7.

## Completion criteria

- A sampler draws `N` admissible parameter sets from the defined mixture prior (`m` log-uniform on `[0.5, 5]`, `Q` uniform on `[−1, 1]`, `l` uniform on `[−2, 2]` as absolute lengths; `a` uniform on `[−a_max, a_max]` with probability `1 − pNear`, or one of the four near-singular atoms with probability `pNear`) and returns them as `(N, 4)` in order `(m, Q, a, l)`, rejecting and resampling inadmissible draws, with the same master seed reproducing the same `N` sets exactly (FR-1, FR-2, FR-3).
- Near-singular spins are represented by construction: `nNear = max(1, round(pNear · N))` samples are assigned one of the four near-singular values (resampled as near-singular if rejected), and the exact `a = 0`/`±a_max` mapping never emits a singular value (FR-4, FR-5).
- Gaussian noise with a single dataset-level `σ` (radians, `σ ≥ 0`) is applied to the sky angles `(θ, ψ)`; the noisy `θ'` is stored un-clamped, `ψ` is wrapped to `[0, 2π)`, and `(x, y)` is recomputed via the stereographic projection; `σ = 0` returns the exact raw boundary, and a fixed seed reproduces identical noise (FR-6, FR-7, FR-8, FR-13).
- A forward-model `RuntimeError` on some rows triggers resampling (up to 10 attempts) and a clear error if retries are exhausted (FR-9).
- Every sample has queryable metadata (parameters, master seed, `N`, split, `σ`, `N_r`, `pNear`, identifier) in SQLite, and its bulk array is stored in `.npy` as a single `(N, 2·N_r − 2, 5)` float64 array (columns `(x, y, θ, ψ, r_p)`, noisy angles, verbatim `r_p`) that reloads bit-for-bit via the row index (FR-10, FR-11).
- The dataset is split into disjoint train/validation/test subsets using a seeded permutation with the subset proportions given by the caller-supplied fractions `splitFrac` (default `(0.8, 0.1, 0.1)`, summing to 1) and the stated rounding rule, with the non-empty-subset condition enforced (invalid fractions or `N` too small raise a `ValueError`), and the subset recorded as a per-sample `split` label (FR-12).
- The seed topology (master seed → PCG64 → three spawned child streams) is implemented and documented (FR-3, FR-15).
- `N_r < 3` raises a `ValueError`, and the duplicate-seed and environment-drift guarantees hold (FR-14, FR-15).
- The whole pipeline is reproducible end-to-end from one master seed (NFR-1), computes the `N` boundaries via a single `shadowBoundaryBatch` call with vectorized noise (NFR-3), introduces no new dependency (NFR-2), fails clearly on overwriting an existing dataset unless the overwrite flag is set (NFR-5), and is covered by tests that pass under `uv run pytest` (NFR-4).

## Open questions

None.
