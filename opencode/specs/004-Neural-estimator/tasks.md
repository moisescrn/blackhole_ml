# Tasks 004 — Neural estimator

Dependency order. Tests-first where stated (write the failing test, implement,
run `uv run pytest`, then green). Each task ≈ 20–30 min. 9 tasks; no split
needed. The dataset loader (`data_generation.loadDataset`) is imported as-is and
the stored split labels are used UNCHANGED. `inference/model.py` and
`inference/train.py` are the two modules this spec fills; `tests/test_model.py`
and `tests/test_train.py` are the new test files (both use the `test_mcmc.py`
`sys.path` preamble to import the `inference/` namespace package). `M = 2·N_r − 2`,
input dim `2·M`, target dim 3 (folded `(|Q/m|, a/m, |l/m|)`).

- [x] **T1. `flattenXY` + `computeTargets` in `inference/train.py` + tests.** FR-2, FR-4
  - Done when: `flattenXY(arrBoundary (N,M,5))` returns `(N, 2M)` whose row is the
    point-interleaved `[x0,y0,x1,y1,…,x_{M−1},y_{M−1}]` (via
    `arrBoundary[:, :, :2].reshape(N, 2*M)`, reading only columns `x,y` and never
    `θ,ψ,r_p`); `computeTargets(arrParams (N,4) cols (m,Q,a,l))` returns `(N, 3)`
    folded `(|Q/m|, a/m, |l/m|)` (signed `a/m`); `tests/test_train.py` is green and
    checks the interleaving order against a hand-built vector, that the angle/`r_p`
    columns are ignored (sentinel values), and the folded/signed targets on a
    known `(m,Q,a,l)` row.

- [x] **T2. `fitNormalization` + `applyNormalization`/`invertNormalization` + tests.** FR-5
  - Done when: `fitNormalization(arrTargets (N,3), arrSplit (N,))` returns
    `(mean (3,), std (3,))` computed over the `split == 0` rows ONLY (population
    std, `np.std(ddof=0)`), raising `ValueError` on a zero train-split std;
    `applyNormalization(arrT, mean, std) = (arrT − mean)/std` and
    `invertNormalization(arrZ, mean, std) = arrZ·std + mean` broadcast per
    parameter; `tests/test_train.py` is green and checks: the stats ignore
    test/val rows (mutate a `split != 0` row to an extreme value, stats unchanged),
    `apply` gives zero-mean/unit-std on the train split, and
    `invert(apply(t)) == t` elementwise.

- [x] **T3. `NeuralEstimator` + `CNNEstimator` + `buildModel` + `ACTIVATIONS` in `inference/model.py` + tests.** FR-3, FR-4
  - Done when: `NeuralEstimator(inputDim, hiddenSizes, activation, outputDim=3)`
    builds a `nn.Sequential` of `Linear→act` per hidden width then a final
    `Linear(…, 3)` with no activation, and `forward(x (B,2M)) -> (B,3)`; empty
    `hiddenSizes` → a single `Linear(inputDim, 3)`; unknown `activation` raises
    `ValueError`; `CNNEstimator` reshapes `(B,2M)->(B,2,M)` and ends in the same
    3-output head; `buildModel(config, inputDim)` returns `NeuralEstimator` for
    `kind="mlp"`/default and `CNNEstimator` for `kind="cnn"`, `ValueError` for an
    unknown kind; `tests/test_model.py` is green and checks the forward shape, the
    layer count, the empty-hidden and unknown-activation/kind errors, and the
    two-branch `buildModel` selection.

- [x] **T4. `trainModel` (batched loop + Adam + early stopping) + tests.** FR-5, FR-6, NFR-3
  - Done when: `trainModel(model, arrXTrain, arrYTrain, arrXVal, arrYVal, iEpochs,
    iBatchSize, fLr, iPatience, fMinDelta, iSeed)` seeds
    `torch.manual_seed(iSeed)` and builds a `DataLoader(..., batch_size=iBatchSize,
    shuffle=True, generator=torch.Generator().manual_seed(iSeed))`, trains with
    `Adam(model.parameters(), lr=fLr)` and `F.mse_loss(reduction="mean")` (batched,
    no per-sample loop), evaluates the validation split as one full no-shuffle
    batch, records per-epoch train/val loss, treats `valLoss < best − fMinDelta`
    as improvement (strict `<` when `minDelta=0`), counts consecutive
    non-improvements, breaks at `patience`, restores the deep-copied best state via
    `model.load_state_dict(bestState)`, and returns `{trainLoss, valLoss,
    bestEpoch, bestValLoss, bestState}`; raises `ValueError` for `epochs < 1` or
    `patience < 1`; `tests/test_train.py` is green and checks: history length
    `== epochs` when not triggered, restored weights `== bestState`, early stop
    when a plateau persists (`len(history) < epochs`, `bestEpoch == argmin(valLoss)`),
    `minDelta` treating a sub-`minDelta` drop as non-improving, and the
    `epochs=0`/`patience=0` `ValueError`.

- [x] **T5. `evaluate` (per-param MAE/RMSE, de-normalized folded) + tests.** FR-7
  - Done when: `evaluate(model, arrX, arrYFolded, mean, std)` runs the model in
    `eval()`/`no_grad()`, predicts `(n,3)`, applies `invertNormalization(pred,
    mean, std)` to ratio units, computes `mae = mean(|err|, axis=0)` and
    `rmse = sqrt(mean(err², axis=0))` against the FOLDED `arrYFolded`, and returns
    `{"mae": NDArray(3,), "rmse": NDArray(3,)}`; `tests/test_train.py` is green and
    checks, on a fixed `(n,3)` folded target with a known predicted offset, that
    MAE/RMSE equal the hand-computed ratio-unit values and have shape `(3,)`.

- [x] **T6. `trainEstimator` wiring + `writeResults` + artifacts + overwrite + tests.** FR-1, FR-8
  - Done when: `trainEstimator(config, run_id, out_dir, overwrite)` checks
    `{out_dir}/{run_id}` exists and `overwrite=False` → `FileExistsError` (fail
    fast, before training), loads via `loadDataset(join(datasetDir,"dataset.db"),
    join(datasetDir,"shadows.npy"))`, derives `inputDim = 2·(2·N_r − 2)` from the
    loaded `cfg["N_r"]`, splits by the STORED labels (`arrSplit == 0/1/2`),
    computes `flattenXY`/`computeTargets`/z-score, builds the model, calls
    `trainModel`, evaluates val and test, and writes `{run_id}.json` (via
    `json.dumps(..., indent=2)` with `config`, `dataset`, `normalization`,
    `results`) and `torch.save(state_dict, {run_id}.pt)` into
    `{out_dir}/{run_id}/`, returning the report dict; `tests/test_train.py` is
    green and checks on a tiny generated dataset (`generateDataset(N=20, σ=0.1,
    nR=16, splitFrac=(0.6,0.2,0.2), seed=…, sOutDir=tmp_path)`) that both files
    exist, the JSON carries the full `config` (hiddenSizes, activation, batchSize,
    epochs, lr, optimizer, seed, patience, minDelta, inputDim), `dataset` (dir,
    seed, N, N_r, sigma, pNear), `normalization` (mean/std `(3,)`), and `results`
    (loss history, bestEpoch, finalLoss, per-param val/test `mae`/`rmse`), and
    that a same-`run_id` re-run raises `FileExistsError` while `overwrite=True`
    succeeds.

- [x] **T7. Determinism (seed everything) + tests.** FR-9
  - Done when: `trainEstimator` sets `torch.manual_seed(config["seed"])` before
    building the model/optimizer and passes the same seed to the DataLoader
    shuffle `Generator`, with no other stochastic step; `tests/test_train.py` is
    green and checks that two `trainEstimator` runs with identical config/seed on
    the same tiny dataset return identical reported metrics (finalLoss, per-param
    MAE/RMSE) and identical saved weights (exact equality, or `allclose` with a
    tight tolerance per NFR-5), while a different seed differs.

- [x] **T8. End-to-end tiny-dataset run + invalid-config errors + tests.** FR-1, FR-6, FR-7, FR-8, FR-9, NFR-2, NFR-4
  - Done when: a full `trainEstimator` run with `hiddenSizes=[16,16], epochs=3,
    batchSize=8, patience=2, lr=1e-3, seed=…` on the tiny generated dataset
    completes on CPU, `results.test` has finite per-param MAE/RMSE in ratio units,
    and the train/val/test row counts match `loadDataset`'s `arrSplit` (stored
    labels used unchanged, test never trained/normalized); invalid configs raise:
    `epochs=0`, `patience=0`, `batchSize=0`, `lr=0`, `minDelta<0`, unknown
    `activation`, unknown `kind`, a non-positive `hiddenSizes` entry → `ValueError`
    (without touching an existing artifact); `tests/test_train.py` is green and
    covers both the end-to-end run and each invalid-config error.

- [x] **T9. Full verification, lint, memory.** NFR-1, NFR-2, NFR-3, NFR-4, NFR-5
  - Done when: `uv run pytest` passes the full suite (new `tests/test_model.py` +
    `tests/test_train.py` plus the existing 231), `ruff check .` and
    `ruff format --check .` are clean (line-length 85, double quotes), no new
    dependency was added (torch already declared, CPU-only), `pyproject.toml` is
    untouched, the training/evaluation path is tensorized (no per-sample Python
    loop; numba deliberately not used per D5), and `MEMORY.md` is updated with the
    current state, the key decisions (folded targets, interleaved `(x,y)` flatten,
    train-only z-score + leakage guard, MSE+Adam, strict-decrease early stopping
    with best-weight retention, per-run `{run_id}.json`/`.pt` artifacts, one-seed
    determinism, no-numba rationale), and any lessons.
