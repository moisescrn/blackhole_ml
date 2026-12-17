# Spec 004 — Neural estimator

Status: implemented

## Context and objective

Spec 001 gives a deterministic, vectorized forward model (`parameters → shadow boundary`). Spec 002 gives the dataset: true parameters, noisy boundaries of shape `(N, 2·N_r − 2, 5)` with columns `(x, y, θ, ψ, r_p)`, a seeded train/validation/test split, and a loader `loadDataset`. Spec 003 gives the MCMC baseline that infers `(Q, a, l)` at fixed `m = m_true` from the noisy sky angles, producing per-parameter 68% HDIs and a consistency check.

This spec covers **Step 6 ("Neural-network estimator")**: a fast, amortized regression network that maps one noisy shadow boundary to its black-hole parameters, to be compared against the Spec-003 baseline. Its scope is:

1. a multi-layer perceptron (MLP) on the sampled boundary curve, with an optional small 1D-CNN only if it proves useful;
2. a regression loss on **normalized** target parameters, **early stopping** on the validation split, and a **per-parameter error** report on the test split;
3. an optional (deferred) distributional output — mean + variance, or a mixture density network — so the estimator can report uncertainties comparable to MCMC.

An additional hard requirement from the user: the network's number of layers/nodes is **not fixed** — the user will try different setups manually. The system must therefore support a **caller-supplied architecture configuration**, and must store the results of **each** trained setup (configuration, seed, loss history, per-parameter test error, model weights) in a **separate artifact**, so different setups can be compared side by side without code changes.

The objective is a reproducible, configurable, CPU-only amortized estimator whose per-parameter accuracy can be read off a per-setup artifact; the actual MCMC-vs-NN comparison is a later step (Step 7) and out of scope here.

## Users

- **The inference pipeline developer**, who trains the estimator and compares it to the MCMC baseline.
- **The physicist / author**, who needs per-parameter errors that are faithful to the physics (mass-scale and sign degeneracies) and uncertainties comparable to the MCMC posteriors.
- **The experimenter**, who tries many network architectures manually and needs each setup's results isolated in its own artifact for comparison.

## User stories

- US-1. As the inference pipeline developer, I want to train an MLP that maps a noisy shadow boundary to the black-hole parameters, so that I have a fast amortized estimator to compare against the MCMC baseline.
- US-2. As the physicist, I want the loss computed on normalized parameters and the error reported per parameter (folded to magnitudes where the physics is sign-degenerate), so that I can judge accuracy per physical parameter rather than as one blended number.
- US-3. As the experimenter, I want to supply the number and size of the hidden layers as configuration (and optionally try a 1D-CNN), so that I can explore architectures manually without editing code.
- US-4. As the experimenter, I want each trained architecture's results written to a separate artifact, so that I can compare different setups without overwriting one another.
- US-5. As the physicist, I want an optional distributional output (mean + variance / MDN) so that the estimator can also report uncertainties comparable to the MCMC posterior (deferred).

## Definitions

- **Shadow sample.** One noisy boundary row of a Spec-002 dataset: shape `(2·N_r − 2, 5)`, columns `(x, y, θ, ψ, r_p)`, where `θ, ψ` are the noisy sky angles and `(x, y)` is the stereographic projection of those noisy angles.
- **Input representation.** The plane curve `(x, y)` of one shadow, flattened to a fixed vector of `2·(2·N_r − 2)` values, INTERLEAVED point-by-point as `[x_0, y_0, x_1, y_1, …, x_{M−1}, y_{M−1}]` with `M = 2·N_r − 2`. The optional 1D-CNN treats the same data as an `M`-point sequence with 2 channels `(x, y)`.
- **Target parameters.** The dimensionless FOLDED magnitudes `(|Q/m|, a/m, |l/m|)`, computed from the stored metadata as `|Q/m|`, `a/m`, `|l/m|`. `Q/m` and `l/m` are folded to magnitudes because their signs are unidentifiable (4-fold sign degeneracy); `a/m` stays signed (its sign encodes spin direction). `m` is unidentifiable (see Mass-scale degeneracy) and is never predicted.
- **Normalized targets.** The FOLDED targets after a per-parameter z-score: for each of the three folded targets, subtract the training-set mean and divide by the training-set standard deviation, so the loss weights each parameter equally. The inverse transform is applied to report errors in the original (ratio) units.
- **Per-parameter error.** The MAE and RMSE reported separately for each target parameter on the test split, in the original ratio units after de-normalization, computed on the FOLDED targets `(|Q/m|, a/m, |l/m|)`.
- **Architecture configuration (setup).** The caller-supplied description of the network shape: the number of hidden layers, their widths, and the activation. Two runs differ in setup when any of these differs; the seed, dataset, and normalization are also part of the configuration for reproducibility.
- **Run artifact.** The separate result of one trained setup, identified by an explicit, caller-supplied **run id**, written to a caller-supplied **output directory** in a run-specific directory `{out_dir}/{run_id}/` containing two files — `{run_id}.json` (the full configuration, the per-parameter validation/test error, the final loss, and the loss history) and `{run_id}.pt` (the trained model weights) — so different setups can be compared side by side without overwriting.
- **Early stopping.** Stopping training when the validation loss has not improved for a caller-configurable number of consecutive epochs (`patience`); the weights from the best-validation epoch are retained.
- **Mass-scale degeneracy.** The plane coordinates `(x, y)` are dimensionless and independent of `m` (they depend only on `a/m, Q/m, l/m`); `r_p` is the only `m`-dependent returned quantity. Hence `m` is unidentifiable from the shadow shape alone, exactly as in Spec 003.
- **Sign degeneracy of `Q` and `l` (4-fold).** At the equatorial observer, `Q` and `l` enter only through `Q²` and `l²`, so `(m, Q, a, l)` and `(m, ±Q, a, ±l)` produce identical shadows; `a` is not degenerate (its sign encodes spin direction). The fold to magnitudes happens at the TARGET level: the network predicts `|Q/m|` and `|l/m|` directly, and the loss and per-parameter error are computed on those folded targets.

## Functional requirements

- FR-1. THE SYSTEM shall load one Spec-002 dataset via `loadDataset` and use its stored split labels UNCHANGED (the dataset is never re-partitioned). THE SYSTEM shall train on the train split, use the validation split for early stopping, and report the final per-parameter error on the test split. Test-split samples shall never influence training, early stopping, or any normalization statistic.

- FR-2. THE SYSTEM shall construct, for each shadow sample, a fixed-length input vector of dimension `2·(2·N_r − 2)` by flattening the plane curve `(x, y)` INTERLEAVED point-by-point as `[x_0, y_0, x_1, y_1, …, x_{M−1}, y_{M−1}]` with `M = 2·N_r − 2`. WHILE the dataset is fixed, this dimension is constant across all samples of that dataset (the sky angles `(θ, ψ)` are not used as input).

- FR-3. THE SYSTEM shall provide a feed-forward multi-layer perceptron (MLP) that maps the input representation (FR-2) to the folded target parameters (FR-4). The number of hidden layers, the number of units in each hidden layer, and the activation shall be caller-supplied, so different setups can be tried manually without code changes. The MLP is REQUIRED for v1. THE SYSTEM may additionally provide a small 1D-CNN over the ordered boundary points as an alternative input encoder; the 1D-CNN is OPTIONAL, and IF implemented it shall be trained and reported through the SAME per-run artifact and interface (identical per-parameter metrics), with no separate verification required in v1.

- FR-4. THE SYSTEM shall predict exactly THREE outputs — the dimensionless FOLDED magnitudes `(|Q/m|, a/m, |l/m|)` — computed from the stored metadata as `|Q/m|`, `a/m`, `|l/m|`, and shall not attempt to identify `m` from the shadow shape (mass-scale degeneracy). `Q/m` and `l/m` are folded to magnitudes because their signs are unidentifiable; `a/m` stays signed.

- FR-5. THE SYSTEM shall compute the training loss as the MEAN squared error (MSE, mean reduction over samples and parameters) between the network output and the z-score-normalized FOLDED targets `(|Q/m|, a/m, |l/m|)`. THE SYSTEM shall z-score normalize each folded target per parameter using the training-split mean and standard deviation only, apply the same statistics unchanged to the validation and test splits, and apply the inverse transform when reporting errors in the original (ratio) units.

- FR-6. THE SYSTEM shall apply early stopping: "improvement" is a STRICT decrease of the validation loss versus the best-so-far (optionally requiring a caller-configurable minimum improvement tolerance `minDelta`). WHEN the validation loss has not improved for `patience` consecutive epochs, THEN training stops and the model weights from the epoch with the best validation loss are retained. IF `patience` is never reached, THEN training runs the full epoch budget. IF `patience` or the epoch budget is not a positive integer, THEN THE SYSTEM shall raise a `ValueError`.

- FR-7. THE SYSTEM shall report the error on the test split **per parameter** as the MAE and the RMSE, computed on the de-normalized (inverse z-scored) FOLDED targets `(|Q/m|, a/m, |l/m|)` in the original ratio units, so per-parameter accuracy can be assessed. The folded convention (`|Q/m|`, `|l/m|` magnitudes, signed `a/m`) matches the Spec-003 coverage check, so the two estimators use the same parameter convention; the actual MCMC-vs-NN comparison is a later step (Step 7) and out of scope here.

- FR-8. WHEN a training run is executed with a given architecture configuration and seed, THE SYSTEM shall store that run's results in a **separate artifact** identified by an explicit, caller-supplied **run id**, written to a caller-supplied **output directory**, distinct from every other run's artifact, so different setups can be compared without overwriting. Each run shall write two files in a run-specific directory: `{out_dir}/{run_id}/{run_id}.json` and `{out_dir}/{run_id}/{run_id}.pt`. THE SYSTEM shall record in `{out_dir}/{run_id}/{run_id}.json`: the architecture (layer sizes, activation), the seed, the batch size and the data-loader shuffle/seed, the loss (MSE) and its reduction (mean), the optimizer name and settings (e.g. Adam with a stated learning rate), the input dimension and the dataset `N_r`, the per-parameter normalization statistics (training-split mean and std per folded target), the dataset identity (the dataset folder and its loaded configuration: seed, N, N_r, sigma, pNear), the epoch budget, patience, and (if used) the minimum improvement tolerance; plus the loss history (training and validation per epoch), the per-parameter validation and test error (FR-7), and the final loss. `{out_dir}/{run_id}/{run_id}.pt` shall contain the trained model weights sufficient to reload the model. IF a run with the same `run_id` already exists in the output directory, THEN THE SYSTEM shall raise a clear error unless an explicit overwrite flag is set; THE SYSTEM shall never silently overwrite an existing artifact.

- FR-9. WHEN the same dataset, configuration, and seed are provided, THE SYSTEM shall reproduce the same trained model weights and the same reported metrics bit-for-bit within the same environment (Python, NumPy, torch, and PRNG versions, plus torch CPU determinism settings), by seeding the network initialization and any stochastic training step (e.g. data-loader shuffling). Tests may compare reproduced values with a small numeric tolerance.

- FR-10 (future work, deferred). THE SYSTEM does NOT implement a distributional output in v1. A future version may predict a distribution over the parameters — a mean plus a variance, or a mixture density network — instead of a single point, so the estimator can report uncertainties comparable to MCMC; when that is implemented, the regression loss would be replaced by the negative log-likelihood of the predicted distribution and the artifact would additionally store the predicted per-parameter uncertainty. No conditional path for it exists in v1.

## Non-functional requirements

- NFR-1 (Stack simplicity). No new dependency or package shall be introduced. `torch` is already declared in `pyproject.toml`; training runs on CPU (torch is installed CPU-only). Test files required by this spec, and the runtime output artifacts (`{run_id}.json`, `{run_id}.pt`, and their output directory), are allowed.

- NFR-2 (CPU-only). THE SYSTEM shall train and evaluate on CPU; it shall not assume a GPU is present.

- NFR-3 (Minimize Python loops). THE SYSTEM shall perform the training loop and evaluation using batched tensor operations (no per-sample Python loop in the inner path); dataset loading shall reuse the stored arrays without re-running the forward model.

- NFR-4 (Tests as a gate). The behavior described by FR-1 through FR-9 shall be covered by automated tests, and `uv run pytest` shall pass (constitution principle 3). The optional FR-10 and any visual comparison are excluded from the automated-test gate.

- NFR-5 (Reproducibility). Determinism (FR-9) is guaranteed bit-for-bit only within the same environment (Python, NumPy, torch, PRNG versions, and torch CPU determinism settings); tests may compare reproduced values with a small numeric tolerance.

## Edge cases

- **Mass-scale degeneracy.** `m` is unidentifiable from `(x, y)`; the targets are the folded ratios `(|Q/m|, a/m, |l/m|)` computed from metadata, so the network is never asked to recover `m` from the shadow alone.
- **4-fold sign degeneracy.** The signs of `Q/m` and `l/m` are unidentifiable, so the fold to magnitudes happens at the TARGET level (`|Q/m|`, `|l/m|`), not only at reporting; the network never has to predict a sign it cannot recover.
- **Normalization leakage.** Normalization statistics (e.g. mean/std of z-scoring) must be computed on the train split only and applied to validation/test; computing them on the whole dataset would leak test information.
- **Dataset with a different number of points.** The input dimension depends on the dataset's `N_r` (via `2·N_r − 2`); a configuration trained on one `N_r` cannot be applied to another `N_r`. THE SYSTEM shall derive the input dimension from the loaded dataset and reject a configuration that is inconsistent with it.
- **Small validation split.** Early stopping is based on the validation loss; the validation split must be non-empty (guaranteed by Spec 002's split validation) and a very small validation split may make the best-epoch selection noisy.
- **`patience = 0` or full budget.** `patience` must be a positive integer; if the full epoch budget is exhausted without triggering early stopping, the final weights are the best-validation weights seen so far.
- **Noisy `θ'` out of range.** The stored noisy `θ'` is un-clamped (may be negative or exceed `π/2`), but it does not enter the network: the input is the plane curve `(x, y)`, which is already the stereographic projection of the noisy angles.
- **`ψ` discontinuity.** The stored `ψ` is wrapped into `[0, 2π)` and the plane curve `(x, y)` is continuous; because the input uses `(x, y)`, neither the `2π` wrap nor any angle discontinuity enters the network.
- **Distributional head degeneracy (FR-10 only).** If a distributional head is later added, its variance must be kept positive (e.g. softplus) so the negative log-likelihood is finite.
- **Noiseless dataset (`σ = 0`).** Training is defined for any `σ ≥ 0`; a noiseless dataset would make the regression near-deterministic, but this spec does not forbid it (unlike the MCMC baseline, which required `σ > 0`).

## Out of scope

- **MCMC baseline** (Step 5), already specified in Spec 003; only the comparison point (FR-7) is referenced here.
- **Forward-model validation** (Step 3) and **dataset generation** (Step 4), which are trusted from Specs 001 and 002.
- **Free observer position / inclination** as parameters; the observer remains fixed (`r_O = 5 m`, `ϑ_O = π/2`).
- **Blur and partial-occlusion** noise modes (deferred in Spec 002).
- **The distributional output (mean + variance / MDN)** for v1 — deferred.
- **Automatic architecture search / hyperparameter optimization.** The user selects setups manually; the system only runs and stores one setup per invocation.
- **A formal, large-N calibration study** of the estimator against the generative distribution; this spec reports per-parameter error on the test split of one dataset.

## Completion criteria

- A loaded Spec-002 dataset is used with its stored split labels UNCHANGED (FR-1), and an MLP with a caller-supplied architecture (number of hidden layers, their widths, and the activation) maps the `(x, y)`-flattened, point-interleaved input vector of dimension `2·(2·N_r − 2)` (FR-2) to the three folded ratio targets `(|Q/m|, a/m, |l/m|)` (FR-4), with the input dimension derived from the dataset's `N_r` (FR-2).
- An MSE regression loss is computed on the per-parameter z-score-normalized folded targets (FR-5), with normalization statistics taken from the train split only and de-normalized for reporting, and early stopping retains the best-validation weights using a caller-configurable `patience` and strict-decrease improvement (FR-6).
- Per-parameter test error is reported as MAE and RMSE in the original (ratio) units on the de-normalized folded targets `(|Q/m|, a/m, |l/m|)` (FR-7), using the same folded convention as the Spec-003 coverage check.
- Each trained run's results are stored under an explicit run id in a caller-supplied output directory as `{out_dir}/{run_id}/{run_id}.json` (full configuration, seed, dataset identity, per-parameter validation/test error, final loss, loss history) and `{out_dir}/{run_id}/{run_id}.pt` (model weights), with a clear error on an existing run id unless an overwrite flag is set (FR-8).
- A fixed dataset, configuration, and seed reproduce the same trained model weights and metrics (FR-9, NFR-5).
- The MLP is implemented and required for v1; the 1D-CNN is optional and, if implemented, is trained and reported through the same per-run artifact/interface (FR-3). The v1 output is a point estimate of the three folded ratios `(|Q/m|, a/m, |l/m|)`, and the distributional head (FR-10) is future work, not implemented in v1.
- No new dependency is introduced, training runs on CPU (NFR-1, NFR-2), the inner training/evaluation path is tensorized (NFR-3), and the behavior is covered by automated tests that pass under `uv run pytest` (NFR-4).

## Open questions

None.
