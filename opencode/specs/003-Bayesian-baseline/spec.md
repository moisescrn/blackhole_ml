# Spec 003 — Bayesian baseline

Status: implemented

## Context and objective

Spec 001 gives a deterministic, vectorized forward model: a parameter set `(m, Q, a, l)` is mapped to the sampled shadow boundary, either as plane points `(x, y, θ, ψ, r_p)` or (with `project=False`) as sky angles `(θ, ψ, r_p)`. Spec 002 gives the noise model (independent zero-mean Gaussian noise of standard deviation `σ` on the sky angles `θ` and `ψ`, with the noisy `θ'` stored un-clamped and `ψ` wrapped into `[0, 2π)`, after which `(x, y)` is recomputed via the stereographic projection) and the dataset (true parameters, noisy boundaries, split labels and configuration stored in `data/N{num}_P{numb}/dataset.db` + `shadows.npy`, reloadable via `loadDataset`).

This spec covers **Step 5 ("Bayesian baseline")** in full, i.e. all of its points:

1. a **likelihood on the boundary curve** together with **priors**, and an **emcee sampler run in vectorized mode** (to cut Python overhead);
2. **convergence diagnostics** — integrated autocorrelation time and R-hat — plus **corner plots**;
3. a check that the **posterior is consistent with the truth** on simulated data.

The objective is a reproducible, verifiable Bayesian inference baseline: given one or more noisy shadows (default 3) with known true parameters, produce posterior samples, convergence diagnostics and a corner plot, and confirm that the recovered posterior is consistent with the true parameters that generated the shadow. The baseline is the reference against which the neural estimator (Step 6) will later be compared.

## Users

- **The inference pipeline developer**, who implements the MCMC baseline and later compares it to the neural estimator.
- **The physicist / author**, who needs a statistically correct posterior (likelihood faithful to the noise model, prior faithful to the valid domain) and trustworthy convergence diagnostics.
- **The evaluator / analyst**, who runs the baseline on simulated data and reads the corner plot and coverage report to judge whether the inference is sound.

## User stories

- US-1. As the inference pipeline developer, I want a log-likelihood that is consistent with the Spec-002 noise model, so that my posterior is statistically correct and comparable to the neural estimator.
- US-2. As the inference pipeline developer, I want to draw posterior samples with a vectorized ensemble sampler, so that the baseline is tractable on CPU without per-walker Python loops.
- US-3. As the physicist, I want convergence diagnostics (autocorrelation time and R-hat) and a corner plot, so that I can trust that the sampler has converged and visualize the marginal and joint posteriors.
- US-4. As the physicist, I want to verify that the posterior covers the true parameters on simulated data (one or more shadows, default 3), so that I can validate the baseline before using it as a reference.

## Definitions

- **Observed shadow (`d`).** One noisy boundary from a Spec-002 dataset: a single row of the bulk array, of shape `(2·N_r − 2, 5)` with columns `(x, y, θ, ψ, r_p)`, where `θ` and `ψ` are the **noisy** angles and `(x, y)` is the stereographic projection of those noisy angles. Its true parameters `(m, Q, a, l)` and the noise configuration `σ` are stored alongside it. The **observation** the likelihood conditions on is the stored NOISY angles `(θ', ψ')` — i.e. columns 2 and 3 (0-indexed) of the boundary row.
- **Candidate parameter set (`θ_p`).** The three black-hole parameters `(Q, a, l)` the sampler proposes, at a fixed mass `m` (see FR-3).
- **Noiseless prediction.** The sky angles `(θ, ψ)` the forward model computes for a candidate parameter set via `shadowBoundaryBatch(..., project=False)` (columns `(θ, ψ, r_p)`), which is the model's prediction of the noise-free angles.
- **Index correspondence.** The observed noisy angles and the noiseless prediction share the same parameter-independent fraction grid `t = linspace(0, 1, N_r)` and the same branch ordering (upper/lower, Spec 001 FR-9), so point `i` of the observation corresponds to point `i` of the prediction. This is why the likelihood can be evaluated point-by-point and why the stored `r_p` is genuinely unnecessary.
- **Circular difference.** The shortest angular separation `circ(ψ' − ψ) = ((ψ' − ψ + π) mod 2π) − π`, always in `[−π, π)`. It is used for the `ψ` residual because `ψ` is a `2π`-periodic angle stored wrapped into `[0, 2π)`. It is the leading term of the wrapped-normal (circular Gaussian) likelihood, an approximation valid for small `σ` (`≲ 0.3` rad).
- **Log-likelihood (`ℓ`).** The natural logarithm of the probability of the observed noisy angles under a candidate parameter set and the Spec-002 noise model: `ℓ(θ_p) = ln p(d | θ_p)`, a Gaussian on the angles (see FR-2).
- **Prior (`p(θ_p)`).** A proper, finite, FLAT prior over the box `Q ∈ [−1, 1]`, `l ∈ [−2, 2]`, `|a| ≤ a_max` where `a_max² = m² + l² − Q² > 0` (when `a_max² ≤ 0` the set is inadmissible, so `−∞`), with `a_max = √(m² + l² − Q²)` computed from the fixed `m` and the proposed `Q, l` (see FR-4). It is deliberately DIFFERENT from the Spec-002 generative prior.
- **Log-probability.** The sum `ln p(d | θ_p) + ln p(θ_p)`, the quantity the sampler evaluates.
- **Admissible domain.** The region of `(m, Q, a, l)` the forward model accepts: `m > 0`; `a_max² = m² + l² − Q² > 0`; `a² ≤ a_max²`; `a ≠ 0`; `|a| ≠ a_max`; `Δ(r_O) > 0` with `r_O = 5 m`. At fixed `m` this is a region in `(Q, a, l)`.
- **Ensemble sampler.** An affine-invariant ensemble MCMC sampler (emcee) running `nW` walkers. In **vectorized mode** the log-probability function receives the ensemble in batched half-ensemble calls per step (emcee's red/blue split): one `(nW, nDim)` call for initialization and `2 × (nW/2, nDim)` calls per step (with `nDim = 3`), returning the corresponding log-probabilities in each batched call — no Python loop over walkers.
- **Run configuration.** The sampler's explicit parameters, with defaults `nW = 32` walkers (≥ 2·`nDim`), `nSteps = 5000` steps, `burnIn = 1000` steps discarded, and `thin = 1` (no thinning by default). These are caller-selectable parameters, not magic constants.
- **Walker initialization.** By default walkers are initialized UNIFORMLY across the prior box (no use of the truth), sampling the ADMISSIBLE subregion by rejection (discarding starts whose log-probability is `−∞`, e.g. `a = 0` or `Δ(r_O) ≤ 0`), so every walker starts with finite log-probability. Initializing "around the truth" is a possible future variant, NOT the default.
- **Integrated autocorrelation time (`τ`).** A timescale (in steps) over which chain samples are correlated, estimated per dimension with emcee's `get_autocorr_time`; the scalar criterion uses `τ = max over the 3 dimensions`, and the effective sample size is `nEff = (nSteps − burnIn) / τ`. Small `τ` (large `nEff`) means the chain mixes well.
- **R-hat (PSRF).** The Gelman-Rubin potential scale reduction factor, comparing between-chain and within-chain variance across INDEPENDENT chains; values near 1 indicate convergence. Each independent emcee run contributes ONE chain — the per-step MEAN of its post-burn-in walkers — and R-hat is computed across the ≥ 4 such chains.
- **Convergence criteria (defaults).** A run is reported "converged" when, over the post-burn-in chains, `R-hat < 1.1` across ≥ 4 independent chains AND `τ < (nSteps − burnIn)/50` (equivalently `nEff > 50`, with `nEff = (nSteps − burnIn)/τ`). These thresholds are stated defaults and are caller-selectable.
- **68% credible interval.** The highest-density interval (HDI) of a marginal posterior containing 68% of the probability mass.
- **Corner plot.** A triangular grid of 1-D marginal posterior histograms (diagonal) and 2-D joint-posterior contours (off-diagonal) for every pair of inferred parameters, produced with the `corner` package (already in `pyproject.toml`). The 2-D "1σ" contour is corner's default `1 − e^{−1/2} ≈ 39.3%` of the joint probability mass.
- **Mass-scale degeneracy.** The plane coordinates `(x, y)` produced by the forward model are dimensionless and independent of `m` (they depend only on `a/m`, `Q/m`, `l/m`); `r_p` is the only returned quantity that scales with `m`. Hence `m` is not identifiable from the shadow shape alone. This baseline fixes `m` to the sample's true mass (FR-3), which removes the degeneracy; the dimensionless ratios are recovered through `(Q, a, l)` at that `m`.
- **Sign degeneracy of `Q` and `l` (4-fold).** At the equatorial observer (`ϑ_O = π/2`) both `Q` and `l` enter the metric only through their squares (`Q²` and `l²`), so `(m, Q, a, l)` and `(m, ±Q, a, ±l)` produce identical shadows. The posterior over `Q` and over `l` is therefore expected to be 4-fold symmetric (two sign modes each), while `a` is NOT degenerate (its sign encodes the spin direction). Coverage checks must therefore fold `Q` and `l` to magnitudes.
- **Truth.** The true parameters `(m, Q, a, l)` stored for the simulated sample under study.

## Functional requirements

- FR-1. THE SYSTEM shall accept as input one observed shadow `d` from a Spec-002 dataset — a single noisy boundary row of the bulk array, of shape `(2·N_r − 2, 5)` with columns `(x, y, θ, ψ, r_p)` — together with its true parameters `(m, Q, a, l)` and the dataset configuration (`σ`, `N_r`), loaded from `data/N{num}_P{numb}/` via the Spec-002 dataset loader (`loadDataset`), identified by a caller-specified sample index and the DATASET master seed (the Spec-002 seed used to reproduce/locate the dataset — distinct from the MCMC sampler seed of FR-7). THE SYSTEM shall take as the observation the stored NOISY angles `(θ', ψ')`, i.e. columns 2 and 3 (0-indexed) of the boundary row.

- FR-2. THE SYSTEM shall define a log-likelihood function `ℓ(θ_p) = ln p(d | θ_p)` that, for a candidate parameter set `θ_p = (Q, a, l)`, computes the noiseless sky angles `(θ, ψ)` via the forward model (`shadowBoundaryBatch(..., project=False)`) and evaluates a Gaussian log-likelihood on the ANGLES:
  `ℓ = −Σ_i [ (θ'_i − θ_i)² + circ(ψ'_i − ψ_i)² ] / (2σ²)`, where the `θ` residual is the plain difference `θ' − θ` (`θ` is not periodic; the un-clamped `θ'` is used exactly as stored), the `ψ` residual is the circular difference `circ(ψ' − ψ)` wrapped to `[−π, π)` (the leading term of the wrapped-normal likelihood, valid for small `σ`), and `σ` is the dataset's fixed noise standard deviation (read from the configuration, NOT inferred). The additive normalization constant is DROPPED because `σ` is fixed: it does not affect the posterior shape and only matters for the marginal evidence, which is out of scope. IF the candidate parameter set is inadmissible or the forward model raises (a `ValueError` for an invalid set or a `RuntimeError` for a failed root solve), THEN the log-likelihood shall evaluate to `−∞` (the move is rejected) and shall NOT raise or abort the chain. THE SYSTEM shall isolate invalid and root-failing rows: inadmissible proposals are masked/pre-filtered BEFORE the batched forward-model call, and root-failing proposals (a `RuntimeError` on some rows of the batch) are isolated by parsing the failing row indices (as Spec 002 did) and mapped to `−∞`, so that a single bad proposal cannot abort a vectorized emcee step.

- FR-3. THE SYSTEM shall infer exactly THREE parameters `(Q, a, l)`, with the mass `m` FIXED to the sample's true mass `m_true` (read from the sample's metadata). Because the shadow shape `(x, y)` is `m`-independent, fixing `m = m_true` removes the mass-scale degeneracy while the dimensionless ratios are recovered through `(Q, a, l)` at the true `m`. THE SYSTEM shall compare the observation and the prediction index-by-index on the shared parameter-independent fraction grid `t = linspace(0, 1, N_r)` (see Index correspondence), and shall NOT use the stored `r_p` in the likelihood.

- FR-4. THE SYSTEM shall define a PROPER, finite, FLAT prior over the region `Q ∈ [−1, 1]`, `l ∈ [−2, 2]`, `|a| ≤ a_max` where `a_max² = m² + l² − Q² > 0` (when `a_max² ≤ 0` the set is inadmissible), with `a_max = √(m² + l² − Q²)` computed from the fixed `m` and the proposed `Q, l`. The log-prior is `0` inside this region AND the admissible domain, and `−∞` outside it OR inadmissible (e.g. `a_max² ≤ 0`, `a = 0`, `|a| = a_max`, or `Δ(r_O) ≤ 0`). This prior is deliberately DIFFERENT from the Spec-002 generative prior (which used a 5% near-singular spin mixture and a log-uniform `m`); the coverage/consistency check is read under THIS inference prior.

- FR-5. THE SYSTEM shall draw posterior samples using an affine-invariant ensemble sampler (emcee) run in **vectorized mode**, so that the log-probability of the ensemble is evaluated in batched half-ensemble calls per step (emcee's red/blue split), with no Python loop over walkers.

- FR-6. THE SYSTEM shall hand the sampler a single log-probability function that is the sum of the log-likelihood (FR-2) and the log-prior (FR-4).

- FR-7. WHEN the same data, the same seed, the same run configuration (`nW`, `nSteps`, `burnIn`, `thin`), and the same initial walker positions are provided, THE SYSTEM shall reproduce the same chain (deterministic given the seed). By default walkers are initialized uniformly across the ADMISSIBLE subregion of the prior box (by rejection of `−∞` starts; no use of the truth).

- FR-8. THE SYSTEM shall estimate the integrated autocorrelation time `τ` with emcee's `get_autocorr_time` and report it, together with the effective sample size `nEff = (nSteps − burnIn)/τ`. Because `get_autocorr_time` returns `τ` per dimension, the scalar criterion uses `τ = max over the 3 dimensions`. IF the estimate is undefined (e.g. an `AutocorrError` for a chain that is too short or unconverged), THEN the system shall report that "convergence not established" rather than silently continuing. THE SYSTEM shall report the result against the convergence criterion `τ < (nSteps − burnIn)/50` (default).

- FR-9. THE SYSTEM shall compute the Gelman-Rubin R-hat (potential scale reduction factor) across at least 4 INDEPENDENT chains (separate emcee runs with distinct seeds/initializations — NOT across the walkers of a single ensemble). Each independent run shall contribute ONE chain — the per-step MEAN of its post-burn-in walkers — and R-hat is computed across the ≥ 4 such chains, reported against the convergence criterion `R-hat < 1.1` (default).

- FR-10. THE SYSTEM shall produce a corner plot of the marginal (1-D) and pairwise joint (2-D) posterior of the three inferred parameters `(Q, a, l)` using the `corner` package (already in `pyproject.toml`), overlaying the true parameter values — the FOLDED magnitudes `|Q_true|` and `|l_true|` and the signed `a_true` — and save it to a file. THE SYSTEM shall render the corner plot in COLOR (colored posterior histograms/contours and colored truth lines, not grayscale). THE SYSTEM shall add a SINGLE figure-level title carrying the true values, `TRUE (m, Q, a, l) = (m_true, |Q_true|, a_true, |l_true|)`, for direct comparison with the posterior (no per-diagonal titles). The inspection of the plot is a MANUAL, human-read artifact, not an automated test.

- FR-11a. THE SYSTEM shall, for each simulated shadow with known true parameters, COMPUTE and REPORT — as an AUTOMATED quantitative check — a per-parameter pass/fail on whether the posterior is consistent with the truth, FOLDING to magnitudes: a boolean for `|Q_true|` within the 68% HDI of the `|Q|` marginal, a boolean for `|l_true|` within the 68% HDI of the `|l|` marginal, and a boolean for `a_true` (signed — `a` is not degenerate) within the 68% HDI of the `a` marginal. THE SYSTEM shall NOT require all three (or all shadows) to pass; the outcomes are reported individually.

- FR-11b. THE SYSTEM shall, as a MANUAL/VISUAL check, verify that the true point — with `|Q_true|`, `a_true`, and `|l_true|` overlaid (the folded magnitudes) — lies within the 2-D "1σ" contour of the corner plot, at corner's default 2-D level `1 − e^{−1/2} ≈ 39.3%` of the joint mass. This check is a manually-inspected artifact and is NOT an automated test.

- FR-12. THE SYSTEM shall run the whole pipeline (load data → log-probability → sample → diagnostics → corner plot → consistency check) end-to-end on a SMALL NUMBER of simulated shadows — by default 3 shadows from the test split (a caller-selectable handful; the test split must contain ≥ 3 samples, raising a clear error otherwise) — and report the result as a CONSISTENCY check (not a statistical coverage verification of a single draw). THE SYSTEM shall write named, assertable output artifacts to a caller-specified output directory: the corner-plot file (e.g. `corner.png`) and a diagnostics report (e.g. `diagnostics.txt` or `.json`) containing the run configuration, `τ`, `R-hat`, the convergence verdict, and the per-parameter HDI/consistency outcome.

## Non-functional requirements

- NFR-1 (Stack simplicity). No new dependency or package shall be introduced. `emcee` and `corner` are already declared in `pyproject.toml`; the sampler runs on CPU (`torch` is installed CPU-only). Test files required by this spec are allowed.

- NFR-2 (Minimize Python loops). THE SYSTEM shall evaluate the log-likelihood vectorized over the `2·N_r − 2` boundary points (no Python loop over points) and, via the emcee vectorized mode (FR-5), over the walkers (no Python loop over walkers). A Python loop over the parameter space is not allowed in the inner path.

- NFR-3 (Tests as a gate). The behavior described by FR-1 through FR-11a shall be covered by automated tests, and FR-12's end-to-end run and consistency REPORTING shall be covered by an automated test that asserts — with a fixed seed — that the check is computed and reported (the per-parameter booleans, the diagnostics, and the named artifacts), without gating on all-pass; `uv run pytest` shall pass (constitution principle 3). FR-11b is a manually-inspected visual check and is explicitly EXCLUDED from the automated-test gate.

- NFR-4 (Reproducibility). WHEN the same data, seed, and run configuration are provided, THE SYSTEM shall reproduce the same chain and the same diagnostics (FR-7), with the same environment-scope caveat as Spec 002 (bit-for-bit only within the same environment).

## Edge cases

- **Invalid proposal.** A walker may propose `Q`/`l`/`a` outside the prior box or outside the admissible region at the fixed `m` (e.g. `a = 0`, `|a| = a_max`, `a² > a_max²`, `m² + l² − Q² ≤ 0`, or `Δ(r_O) ≤ 0`). The log-probability must return `−∞` (FR-2/FR-4) so the move is rejected without crashing the chain.
- **Root failure for an otherwise valid set.** The forward model can raise `RuntimeError` (failed photon-orbit root solve) even for an admissible-looking set; failing rows are isolated (parsed) and mapped to `−∞` so one bad proposal cannot abort a vectorized emcee step (FR-2).
- **Mass-scale degeneracy.** Resolved by fixing `m = m_true` (FR-3); the dimensionless ratios are recovered through `(Q, a, l)`. The stored `r_p` (the only `m`-dependent observable) is not used by the likelihood.
- **4-fold sign degeneracy (`Q` and `l`).** Both `Q` and `l` enter only through their squares at the equatorial observer, so `(m, ±Q, a, ±l)` are indistinguishable; the posterior over `Q` and `l` is 4-fold symmetric. Coverage checks fold `Q` and `l` to magnitudes and the corner plot overlays the folded magnitudes `|Q_true|` and `|l_true|` (FR-10, FR-11a, FR-11b).
- **Near-singular spin.** Posterior mass may concentrate near the excluded boundaries `a = 0` and `|a| = a_max`; the prior assigns them zero probability (FR-4) and the walkers may probe very close to them.
- **Angle noise pushing `θ` out of `[0, π/2]`.** The observed noisy `θ'` is un-clamped (may be negative or exceed `π/2`); the angle-space likelihood (FR-2) must use `θ'` as stored, not re-clamp it.
- **`ψ` wrapping.** `ψ` is `2π`-periodic and stored wrapped into `[0, 2π)`; the likelihood uses the circular difference `circ(ψ' − ψ)` so the `2π` discontinuity is not mistaken for a large residual (FR-2).
- **`σ = 0` (noiseless shadow).** The baseline REQUIRES `σ > 0`: with zero noise the likelihood is a degenerate spike and a consistency check is meaningless. IF `σ = 0`, THEN the system shall raise or warn and not proceed with the consistency check.
- **Short or unconverged chain.** `get_autocorr_time` may raise `AutocorrError`/return `NaN`, or the R-hat may be far from 1; the system shall report "convergence not established" faithfully (FR-8, FR-9) rather than presenting a misleading "converged" result.
- **Boundary of the prior support.** Walkers initialized or stepping onto the box/admissible-region boundary (e.g. `|a|` just above `a_max`) must not produce `NaN`/`inf` log-probabilities; any non-finite log-probability shall be treated as `−∞`.
- **Inference prior ≠ generative prior.** The flat-box inference prior differs from the Spec-002 generative prior; the consistency check is interpreted under the inference prior, not as a calibration guarantee for the generative distribution.

## Out of scope

- **Neural-network estimator** (Step 6), including any comparison against it.
- **Forward-model validation** (Step 3: limit tests, geodesic cross-check). This spec trusts Specs 001 and 002.
- **Free observer position / inclination** as inferred parameters; the observer remains fixed (`r_O = 5 m`, `ϑ_O = π/2`).
- **Blur and partial occlusion** noise modes (deferred in Spec 002).
- **Alternative samplers or inference methods** (nested sampling, variational inference, Hamiltonian Monte Carlo, approximate Bayesian computation) and **model comparison / evidence** computation (the dropped normalization constant in FR-2 only matters for the evidence).
- **Inference of `m` or `r_p`.** The mass is fixed to the sample's true value and `r_p` is not used (FR-3).
- **Statistical coverage guarantees over the generative distribution.** The baseline performs a consistency check on a handful of shadows (FR-12), not a large-N calibration study.
- **"Initialize around the truth"** initialization variant; the default is uniform over the prior box (FR-7).

## Completion criteria

- A Gaussian log-likelihood on the sky ANGLES (FR-2) and a proper flat prior over the `(Q, a, l)` region (FR-4) are defined, consistent with the Spec-002 noise model, and combined into one log-probability function (FR-6); invalid or root-failing candidates return `−∞` without crashing the chain, and bad rows are isolated so one bad proposal cannot abort a vectorized step.
- The inference is over exactly three parameters `(Q, a, l)` with `m = m_true` fixed and `r_p` unused (FR-3), and the observation is the stored noisy angles `(θ', ψ')` (columns 2 and 3) compared index-by-index on the shared fraction grid, with the circular `ψ` residual and fixed `σ` (FR-1, FR-2).
- An emcee ensemble sampler in vectorized mode draws posterior samples with no per-walker Python loop, using batched half-ensemble calls per step (emcee's red/blue split) (FR-5), initialized uniformly over the ADMISSIBLE subregion of the prior box (FR-7), and the log-likelihood is vectorized over the boundary points (NFR-2).
- A fixed seed, run configuration, and initialization reproduce the same chain (FR-7, NFR-4).
- The integrated autocorrelation time `τ` (via `get_autocorr_time`, `τ = max` over the 3 dimensions) and the R-hat across at least 4 independent chains (one chain per run = the per-step mean of its post-burn-in walkers) are computed and reported against the stated convergence criteria (`R-hat < 1.1`, `τ < (nSteps − burnIn)/50`), with undefined diagnostics reported as "convergence not established" (FR-8, FR-9).
- A colored corner plot of `(Q, a, l)` with the folded `|Q_true|` and `|l_true|` and the signed `a_true` overlaid is produced via `corner` and saved, with a single figure title carrying the true values `TRUE (m, Q, a, l) = (m_true, |Q_true|, a_true, |l_true|)` (FR-10).
- The folded consistency check is COMPUTED and REPORTED per shadow and per parameter (a boolean each for `|Q|`, `|l|`, and signed `a` within the 68% HDI) for the default 3 shadows, with the artifacts written (FR-11a); the automated test asserts the check is computed and reported using a fixed seed but does NOT gate on all-pass (a stochastic property). The visual 1σ-contour check (FR-11b, manual) is produced as an artifact.
- The pipeline runs end-to-end on 3 (default) test-split shadows (raising a clear error if the test split has fewer than 3 samples), writes the named artifacts (`corner.png` and a diagnostics report) to a caller-specified directory (FR-12), introduces no new dependency (NFR-1), runs on CPU, and is covered by automated tests — excluding the visual FR-11b — that pass under `uv run pytest` (NFR-3).

## Open questions

None.
