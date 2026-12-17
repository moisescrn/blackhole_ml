# Plan 004 — Neural estimator

Status: implemented

Covers FR-1 … FR-9 and NFR-1 … NFR-5 of `spec.md`. Only the WHAT/HOW of the
configurable MLP regression on the flattened `(x, y)` shadow curve, the
z-scored folded targets `(|Q/m|, a/m, |l/m|)`, the MSE loss with early stopping,
the per-parameter MAE/RMSE report, and the per-run artifact. The optional 1D-CNN
(FR-3) is a same-interface extension; FR-10 (distributional head) and the
Step-7 MCMC-vs-NN comparison are out of scope.

Conventions that apply throughout (from `AGENTS.md` + `pyproject.toml`):
`camelCase` functions, `PascalCase` classes, Hungarian notation for variables,
type hints on every argument and `->` return, ruff with line-length 85 and double
quotes, short precise comments with no spec/FR/task references, English only.
The dataset loader (`data_generation.loadDataset`) is imported as-is; the stored
split labels are used UNCHANGED. The inner path (training loop + evaluation) is
fully tensorized in torch (no per-sample Python loop); the data prep (flatten →
targets → z-score) is trivial vectorized NumPy done once per dataset. No new
dependency: `torch` is already declared in `pyproject.toml` (CPU-only) and the
only new files are the two source modules this spec fills, the test files, and
the runtime artifacts (NFR-1).

## 1. Files and responsibilities

Mapping to EXISTING modules (import only, no edit):

- `src/knn_shadow/data_generation.py` — `loadDataset(sDbPath, sNpyPath)` →
  `(arrParams (N,4) cols (m,Q,a,l), arrBoundary (N,2N_r−2,5) cols
  (x,y,θ,ψ,r_p), arrSplit (N,) ∈ {0,1,2}, cfg {seed,N,sigma,N_r,pNear})`.
  This is the only data ingestion (FR-1); the split labels are never
  re-partitioned.

Modules this spec FILLS:

- `inference/model.py` — the configurable MLP `NeuralEstimator` (REQUIRED, FR-3),
  the optional `CNNEstimator` (FR-3 optional), a module-level `ACTIVATIONS`
  registry, and the factory `buildModel(config, inputDim) -> nn.Module` that
  selects the network from `config["kind"]`.
- `inference/train.py` — data prep (`flattenXY`, `computeTargets`,
  `fitNormalization`, `applyNormalization`, `invertNormalization`), the training
  loop with early stopping (`trainModel`), the per-parameter evaluation
  (`evaluate`), the results writer (`writeResults`), and the top-level driver
  (`trainEstimator`).

NEW files proposed (test files only, allowed by NFR-1 — no new source file beyond
the two placeholders already in the repo, so no approval needed for the source
tree):

- `tests/test_model.py` — FR-3 / FR-4 (forward shape, activation mapping, unknown
  activation → `ValueError`, `buildModel` selection, CNN optional path).
- `tests/test_train.py` — FR-1 / FR-2 / FR-4 / FR-5 / FR-6 / FR-7 / FR-8 / FR-9
  (flatten order/shape, folded targets, train-only z-score + leakage, early
  stopping, per-param MAE/RMSE, artifacts + overwrite refusal, determinism,
  invalid-config errors, end-to-end on a tiny synthetic dataset).

Import note: `inference/` is a namespace package at the project root; the test
files import it with the same two-line `sys.path` preamble as `tests/test_mcmc.py`
(`sys.path.insert(0, str(Path(__file__).resolve().parents[1]))`), because the
editable install only puts `src/` (i.e. `knn_shadow`) on the path, not
`inference/`. No `conftest.py` and no `pyproject.toml` change (constitution
principle 1 / "never touch config files").

## 2. Pure functions

Arrays are `numpy.typing.NDArray[np.float64]` unless noted; scalars are
`float`/`int`. `flattenXY`, `computeTargets`, `fitNormalization`,
`applyNormalization`, `invertNormalization`, `evaluate` are pure (deterministic,
no I/O, no global state). `trainModel` (RNG via seeded DataLoader), `writeResults`
(file I/O) and `trainEstimator` (I/O + RNG) are impure. `M = 2·N_r − 2`; input
dim `2·M`; target dim 3.

```python
# ---- data prep (inference/train.py) ----

# (N, M, 5) -> (N, 2M): interleaved [x0,y0,x1,y1,…,x_{M−1},y_{M−1}]   [FR-2]
def flattenXY(arrBoundary: NDArray) -> NDArray

# (N, 4) cols (m,Q,a,l) -> (N, 3) folded (|Q/m|, a/m, |l/m|)            [FR-4]
def computeTargets(arrParams: NDArray) -> NDArray

# train-split-only z-score stats -> (mean (3,), std (3,))                [FR-5]
def fitNormalization(arrTargets: NDArray, arrSplit: NDArray) -> tuple[NDArray, NDArray]

# z = (t − mean)/std ; t = z·std + mean (per-parameter broadcast)        [FR-5]
def applyNormalization(arrTargets: NDArray, mean: NDArray, std: NDArray) -> NDArray
def invertNormalization(arrNorm: NDArray, mean: NDArray, std: NDArray) -> NDArray

# ---- training / evaluation (inference/train.py) ----

# one batched training run with early stopping (deep-copies best state)  [FR-5, FR-6]
def trainModel(
    model: torch.nn.Module,
    arrXTrain: NDArray,   # (nTrain, 2M)
    arrYTrain: NDArray,   # (nTrain, 3) z-scored folded targets
    arrXVal: NDArray,     # (nVal, 2M)
    arrYVal: NDArray,     # (nVal, 3)
    iEpochs: int, iBatchSize: int, fLr: float,
    iPatience: int, fMinDelta: float, iSeed: int,
) -> dict                # {"trainLoss":[...], "valLoss":[...], "bestEpoch":int,
                         #  "bestValLoss":float, "bestState":OrderedDict}

# per-param MAE/RMSE on the DE-normalized FOLDED targets (ratio units)   [FR-7]
def evaluate(
    model: torch.nn.Module,
    arrX: NDArray,        # (n, 2M)
    arrYFolded: NDArray,  # (n, 3) FOLDED, NOT normalized
    mean: NDArray,        # (3,)
    std: NDArray,         # (3,)
) -> dict                 # {"mae": NDArray(3,), "rmse": NDArray(3,)}

# ---- model (inference/model.py) ----

class NeuralEstimator(torch.nn.Module):  # MLP: Linear→act → … → Linear(3)  [FR-3, FR-4]
    def __init__(self, inputDim: int, hiddenSizes: Sequence[int],
                 activation: str, outputDim: int = 3) -> None: ...
    def forward(self, x: torch.Tensor) -> torch.Tensor  # (B, 2M) -> (B, 3)

class CNNEstimator(torch.nn.Module):    # OPTIONAL 1D-CNN, same output dim   [FR-3]
    def __init__(self, inputDim: int, hiddenSizes: Sequence[int],
                 activation: str, outputDim: int = 3) -> None: ...
    def forward(self, x: torch.Tensor) -> torch.Tensor

ACTIVATIONS: dict[str, torch.nn.Module] = {  # "relu", "tanh", "leaky_relu"
    ...
}

def buildModel(config: dict, inputDim: int) -> torch.nn.Module   # mlp | cnn   [FR-3]

# ---- results writer / driver (inference/train.py) ----

def writeResults(sRunDir: str, sRunId: str, dictReport: dict,
                 objState: dict, bOverwrite: bool) -> None      # json + torch.save [FR-8]

def trainEstimator(config: dict, run_id: str, out_dir: str,
                   overwrite: bool) -> dict                     # full driver  [FR-1, FR-8]
```

The regression loss is torch's `F.mse_loss(pred, target, reduction="mean")`
(mean reduction over samples AND the 3 parameters), applied on the z-scored
folded targets (FR-5). The optimizer is `torch.optim.Adam(model.parameters(),
lr=config["lr"])` (FR-5).

## 3. Algorithm in pseudocode

### 3.1 Data prep: load → flatten → targets → z-score (FR-1, FR-2, FR-4, FR-5)
```
trainEstimator(config, run_id, out_dir, overwrite):
    sRunDir = join(out_dir, run_id)
    if exists(sRunDir) and not overwrite:                 # fail fast, before training
        raise FileExistsError("run '{run_id}' already exists in '{out_dir}'; pass overwrite=True")
    sDbPath = join(config["datasetDir"], "dataset.db")
    sNpyPath = join(config["datasetDir"], "shadows.npy")
    arrParams, arrBoundary, arrSplit, cfg = loadDataset(sDbPath, sNpyPath)
    iNR = cfg["N_r"]; M = 2*iNR − 2; inputDim = 2*M
    arrX   = flattenXY(arrBoundary)                       # (N, 2M) interleaved (x,y)
    arrY   = computeTargets(arrParams)                    # (N, 3) folded (|Q/m|, a/m, |l/m|)
    mean, std = fitNormalization(arrY, arrSplit)          # train-split stats ONLY
    arrYNorm = applyNormalization(arrY, mean, std)        # z-scored folded targets
    maskTrain = arrSplit == 0; maskVal = arrSplit == 1; maskTest = arrSplit == 2
    # test split never influences training, early stopping, or normalization
```
`flattenXY` = `arrBoundary[:, :, :2].reshape(N, 2*M)` (columns 0,1 are `x,y`; C-order
reshape yields point-interleaved `[x0,y0,…]`). `computeTargets` =
`stack([|Q/m|, a/m, |l/m|], axis=1)` from `arrParams` cols `(m,Q,a,l)`. `θ, ψ, r_p`
are never used. `fitNormalization` computes `mean/std` over `arrSplit == 0` only
(population std, `np.std(..., ddof=0)`); a zero train-split std for any target
(degenerate constant) raises `ValueError`.

### 3.2 Model (FR-3)
```
buildModel(config, inputDim):
    hiddenSizes = config["hiddenSizes"]        # list[int], may be [] (→ linear)
    activation  = config["activation"]         # key into ACTIVATIONS, else ValueError
    if config.get("kind", "mlp") == "cnn": return CNNEstimator(inputDim, hiddenSizes, activation)
    return NeuralEstimator(inputDim, hiddenSizes, activation)

NeuralEstimator.forward(x):                     # (B, 2M) -> (B, 3)
    # Sequential: Linear(inputDim→h0), act, Linear(h0→h1), act, …, Linear(hLast→3)
    # no activation on the output layer; exactly 3 outputs
```
`CNNEstimator` (optional) reshapes `(B, 2M) → (B, 2, M)` (2 channels x, y), a few
`nn.Conv1d` layers + a flatten + the same MLP head, same `outputDim = 3`, and is
trained/reported through the identical path (FR-3).

### 3.3 Training loop with early stopping (FR-5, FR-6, NFR-3)
```
trainModel(model, arrXTrain, arrYTrain, arrXVal, arrYVal,
           iEpochs, iBatchSize, fLr, iPatience, fMinDelta, iSeed):
    if iEpochs < 1 or iPatience < 1: raise ValueError("epochs/patience must be positive ints")
    torch.manual_seed(iSeed)                       # network already built with this seed
    optimizer = Adam(model.parameters(), lr=fLr)
    g = torch.Generator().manual_seed(iSeed)       # DataLoader shuffle RNG
    trainLoader = DataLoader(TensorDataset(XTrain, YTrain), batch_size=iBatchSize,
                             shuffle=True, generator=g)
    valX, valY = tensor(arrXVal), tensor(arrYVal)  # val: full batch, no shuffle
    best = +inf; bestState = deepcopy(model.state_dict()); epochsSinceBest = 0
    trainLossHist = []; valLossHist = []
    for epoch in 1..iEpochs:
        model.train(); runLoss = 0; nB = 0
        for xb, yb in trainLoader:                 # batched, tensorized
            optimizer.zero_grad()
            pred = model(xb); loss = mse(pred, yb)  # mean reduction
            loss.backward(); optimizer.step()
            runLoss += loss.item()*len(xb); nB += len(xb)
        trainLoss = runLoss / nB                    # mean over samples
        model.eval()
        with no_grad(): valLoss = mse(model(valX), valY).item()
        trainLossHist.append(trainLoss); valLossHist.append(valLoss)
        improved = valLoss < best − fMinDelta        # strict decrease (minDelta=0 → <)
        if improved: best = valLoss; bestState = deepcopy(model.state_dict());
                     epochsSinceBest = 0
        else: epochsSinceBest += 1
        if epochsSinceBest >= iPatience: break       # stop, best weights retained
    model.load_state_dict(bestState)                 # restore best-val weights
    return {trainLoss, valLoss, bestEpoch, bestValLoss: best, bestState}
```
`epochs` and `patience` must be positive integers, else `ValueError` (FR-6). If
`patience` is never reached, the full epoch budget runs and the best-val weights
seen so far are retained.

### 3.4 Evaluation (FR-7)
```
evaluate(model, arrX, arrYFolded, mean, std):
    model.eval()
    with no_grad(): predNorm = model(tensor(arrX))          # (n, 3)
    predFolded = invertNormalization(predNorm.numpy(), mean, std)  # ratio units
    err = predFolded − arrYFolded                            # (n, 3), folded targets
    mae  = mean(|err|, axis=0); rmse = sqrt(mean(err², axis=0))
    return {"mae": mae, "rmse": rmse}                        # (3,) in ratio units
```
Reported per parameter on the test split (and, for diagnostics, the val split),
on the DE-normalized FOLDED targets `(|Q/m|, a/m, |l/m|)` (FR-7).

### 3.5 Results writing (FR-8)
```
trainEstimator (continued):
    seed = config["seed"]; torch.manual_seed(seed)
    model = buildModel(config, inputDim)
    trainRes = trainModel(model, arrX[train], arrYNorm[train], arrX[val], arrYNorm[val], …)
    valMetrics  = evaluate(model, arrX[val],  arrY[val],  mean, std)
    testMetrics = evaluate(model, arrX[test], arrY[test], mean, std)
    dictReport = {
        "runId": run_id,
        "config": {datasetDir, hiddenSizes, activation, kind, batchSize, epochs, lr,
                   optimizer:"adam", loss:"mse", lossReduction:"mean", seed, patience,
                   minDelta, inputDim},
        "dataset": {"dir": config["datasetDir"], **cfg},     # seed, N, N_r, sigma, pNear
        "normalization": {"targets": ["|Q/m|","a/m","|l/m|"], "mean": mean, "std": std},
        "results": {"lossHistory": {"train":…, "val":…}, "bestEpoch":…,
                    "bestValLoss":…, "finalLoss": bestValLoss,
                    "val": valMetrics, "test": testMetrics},
    }
    makedirs(sRunDir, exist_ok=True)
    writeResults(sRunDir, run_id, dictReport, model.state_dict(), overwrite)
    return dictReport

writeResults(sRunDir, sRunId, dictReport, objState, bOverwrite):
    write join(sRunDir, f"{sRunId}.json") = json.dumps(dictReport, indent=2, allow_nan=False)
    torch.save(objState, join(sRunDir, f"{sRunId}.pt"))
```
`finalLoss` is defined as the best validation loss (the loss of the retained
model). The existence check happens at the very start of `trainEstimator` (fail
fast before the expensive training); `writeResults` writes both files into the
run directory (FR-8).

## 4. Interface

```python
# model (inference/model.py)
class NeuralEstimator(torch.nn.Module): ...
class CNNEstimator(torch.nn.Module): ...            # optional
def buildModel(config: dict, inputDim: int) -> torch.nn.Module

# training (inference/train.py)
def trainEstimator(config: dict, run_id: str, out_dir: str, overwrite: bool) -> dict
```

`config` dict schema (caller-supplied):

```python
config = {
    "datasetDir": str,  # folder containing dataset.db + shadows.npy (data/N{num}_P{numb})
    "hiddenSizes": list[
        int
    ],  # hidden layer widths, caller-supplied; [] = linear model
    "activation": str,  # "relu" | "tanh" | "leaky_relu"
    "batchSize": int,  # > 0
    "epochs": int,  # > 0 (else ValueError, FR-6)
    "lr": float,  # > 0, Adam learning rate
    "patience": int,  # > 0 (else ValueError, FR-6)
    "minDelta": float,  # optional, >= 0, strict-decrease tolerance (default 0.0)
    "seed": int,  # torch manual_seed + DataLoader shuffle seed
    "kind": "mlp" | "cnn",  # optional, default "mlp" (FR-3)
}
```

`trainEstimator` returns the report dict (also written to
`{out_dir}/{run_id}/{run_id}.json`, weights to `{run_id}.pt`).

Error contract:

- `FileExistsError`: `{out_dir}/{run_id}` already exists and `overwrite=False`
  (FR-8; never silently overwrite).
- `ValueError`: `epochs` or `patience` not a positive integer (FR-6); `batchSize`
  not a positive integer; `lr <= 0`; `minDelta < 0`; unknown `activation` or
  `kind`; empty/`None` `hiddenSizes` is ALLOWED (→ linear model) but each entry
  must be a positive integer; a train-split target with zero std (degenerate).

## 5. Decisions, justified with rejected alternatives

- **D1 — Folded targets `(|Q/m|, a/m, |l/m|)` vs signed `(Q/m, a/m, l/m)`.**
  `Q/m` and `l/m` enter the metric only as squares, so their signs are
  unidentifiable (4-fold degeneracy); the fold happens at the TARGET level so the
  network never predicts a sign it cannot recover, and the reported error matches
  the Spec-003 folded coverage convention (`|Q|`, `|l|`, signed `a`). `a/m` stays
  signed (its sign encodes spin direction). Rejected: predicting signed `Q/m, l/m`
  (the loss would penalize an irreducible ±flip, inflating error with no physical
  meaning) and folding only at reporting time (the network would still have to
  commit to a sign). `m` is never predicted (mass-scale degeneracy: `(x,y)` are
  m-independent).
- **D2 — Interleaved point flatten `[x0,y0,…,x_{M−1},y_{M−1}]` vs block flatten
  `[x0…x_{M−1}, y0…y_{M−1}]`.** Interleaving keeps each point's `(x,y)` pair
  adjacent, so a local receptive field in the optional 1D-CNN reads whole points
  (the same `(B, 2, M)` reshape serves both), and it is literally
  `arrBoundary[:, :, :2].reshape(N, 2M)` with no transposition. Rejected: block
  flatten (would need a transpose and splits the `(x,y)` pair across the vector);
  rejected: using the angles `(θ, ψ)` or `r_p` as input (spec fixes the input to
  the plane curve `(x,y)`, which is already continuous and m-independent).
- **D3 — MSE (mean) loss + Adam.** Mean-squared error on the z-scored targets
  weights the three parameters equally and is the standard regression loss;
  z-scoring (train-split mean/std only) makes the loss dimensionless and
  scale-free so no parameter dominates. Adam is the default robust optimizer with
  a single tunable `lr`. Rejected: raw (un-normalized) MSE (the folded ratios have
  different scales — `|l/m|` reaches ~4, `a/m` ~1 — so the large-scale target
  would dominate); a per-parameter weighted MSE (adds hyperparameters the spec
  doesn't ask for); SGD (slower, more tuning) and LBFGS (line-search, awkward
  with minibatches). `minDelta` defaults to 0.0 = strict decrease, exactly FR-6.
- **D4 — Per-run directory `{out_dir}/{run_id}/{run_id}.json` + `{run_id}.pt` vs
  a single flat log.** Each trained setup (architecture + seed + dataset) gets its
  own directory named by the caller's `run_id`, holding the full config
  (including normalization stats and dataset identity), the loss history, the
  per-parameter errors, and the weights, so setups can be compared side by side
  without code changes (US-4). Rejected: appending to one JSON log (runs
  interleave, weights have no home, overwrites); a run id auto-generated from the
  config hash (caller loses explicit, human-readable ids). The existence check
  fails fast at the start, before the expensive training.
- **D5 — No numba.** The hot path is the PyTorch training loop (already tensorized
  by torch), and the data prep (flatten / targets / z-score) is a handful of
  vectorized NumPy calls executed once per dataset, not repeatedly. Nothing meets
  the AGENTS.md "≥3 uses AND worth it" bar — the one-time JIT cost is not
  outweighed by repeated call-time gains, and numba-compiling torch tensors is
  meaningless. Constitution principle 5 ("vectorize first, then consider numba")
  is satisfied by vectorization alone.
- **D6 — Early stopping = strict decrease of val loss, best weights retained.**
  "Improvement" is `valLoss < best − minDelta` (with `minDelta` default 0.0 =
  strict `<`), counting consecutive non-improving epochs against `patience`;
  when triggered, the deep-copied best-val state is restored before evaluation.
  Rejected: `<=` (would never improve at the first plateau); monitoring train loss
  (overfits); saving the last-epoch weights (defeats early stopping). Validation
  is evaluated as one full batch (deterministic, no shuffle), so `bestEpoch` is
  well-defined.
- **D7 — Determinism via one seed, no augmentation RNG.** `torch.manual_seed(seed)`
  is set before building the model and the optimizer, and the DataLoader shuffle
  uses `torch.Generator().manual_seed(seed)`; there is no other stochastic step,
  so the same seed + config + dataset reproduces weights and metrics (FR-9). The
  guarantee is bit-for-bit only within the same environment (torch CPU, PRNG
  versions), and tests may compare with a small numeric tolerance (NFR-5).
  Rejected: reseeding every batch (resets the shuffle stream); a separate seed per
  subsystem (the spec fixes one `seed` in the config).

## 6. Test strategy (pytest, `uv run pytest`)

Tests-first per task (write the failing test, implement, then green). Column in
brackets = the FR/NFR each test covers. `tests/test_model.py` for the model,
`tests/test_train.py` for the rest.

- `flattenXY`: on a synthetic `(N, M, 5)` array, assert shape `(N, 2M)` and that
  the output row equals `[x0,y0,x1,y1,…]` (hand-built interleaving), and that
  columns `(θ,ψ,r_p)` are never read (e.g. set them to sentinel values). [FR-2]
- `computeTargets`: on a synthetic `(N,4)` `(m,Q,a,l)` array, assert
  `[|Q/m|, a/m, |l/m|]` per row (signed `a`, folded `Q`,`l`). [FR-4]
- `fitNormalization`/`applyNormalization`/`invertNormalization`: with a known
  split, assert the mean/std use ONLY `split==0` rows (leakage guard: mutate a
  test-split row to an extreme value and check the stats are unchanged), that
  `apply` gives zero-mean/unit-std on the train split, and that
  `invert(apply(t)) == t`. [FR-5]
- `NeuralEstimator`: forward maps `(B, 2M) -> (B, 3)`; empty `hiddenSizes`
  → a single Linear (still `(B,3)`); non-empty builds one Linear per hidden layer
  + output Linear with no final activation; unknown activation name raises
  `ValueError`. `buildModel` returns `NeuralEstimator` for `kind="mlp"` (default)
  and `CNNEstimator` for `kind="cnn"`. [FR-3, FR-4]
- `trainModel`: with a tiny fixed tensor dataset, assert the loss history has
  `len == epochs` (when early stopping is not triggered), train/val losses are
  finite and non-increasing-ish, `bestState` is restored (model weights equal
  `bestState` after return); with `patience` small enough that a plateau stops
  training early, assert `len(history) < epochs` and `bestEpoch` is the argmin of
  `valLoss`; `minDelta > 0` treats a sub-`minDelta` improvement as non-improving;
  `epochs=0` or `patience=0` raises `ValueError`. [FR-5, FR-6, NFR-3]
- `evaluate`: on a fixed `(n, 3)` folded target and a model that (by construction
  or monkeypatch) predicts a known offset, assert per-param MAE/RMSE equal the
  hand-computed values in RATIO units (after `invertNormalization`), shape `(3,)`,
  and that the metric is computed on the folded targets. [FR-7]
- `trainEstimator` artifacts + overwrite: run on a tiny generated dataset
  (`generateDataset(N=20, σ=0.1, nR=16, splitFrac=(0.6,0.2,0.2), seed=…,
  sOutDir=tmp_path)`), assert `{out_dir}/{run_id}/{run_id}.json` and `.pt` exist,
  the JSON has `config` (hiddenSizes, activation, batchSize, epochs, lr,
  optimizer, seed, patience, minDelta, inputDim), `dataset` (dir, seed, N, N_r,
  sigma, pNear), `normalization` (mean/std `(3,)`), `results` (loss history,
  bestEpoch, finalLoss, per-param `val`/`test` `mae`/`rmse`); a second call with
  the same `run_id` and `overwrite=False` raises `FileExistsError`, and with
  `overwrite=True` succeeds. [FR-1, FR-7, FR-8]
- Determinism: two `trainEstimator` runs with identical config/seed/dataset
  produce identical reported metrics and identical saved weights (exact equality,
  or `allclose` with a tight tolerance per NFR-5); a different seed differs.
  [FR-9]
- Invalid config: `epochs=0`, `patience=0`, `batchSize=0`, `lr=0`, `minDelta<0`,
  unknown `activation`, unknown `kind`, non-positive `hiddenSizes` entry all raise
  `ValueError` (or `FileExistsError` for the overwrite case, as appropriate),
  before/without corrupting an existing artifact. [FR-6, FR-8]
- End-to-end tiny-dataset: `generateDataset` → `trainEstimator` with a small
  `(hiddenSizes=[16,16], epochs=3, batchSize=8, patience=2, lr=1e-3, seed=…)`,
  assert the run completes on CPU, `results.test` has finite per-param MAE/RMSE,
  the stored split labels are used unchanged (train/val/test row counts match
  `loadDataset`'s `arrSplit`), and the test split never appears in training or
  normalization (assert via the leakage guard and the reported split sizes).
  [FR-1, FR-5, FR-7, FR-8, FR-9, NFR-2, NFR-4]

Not automated here: the optional 1D-CNN's comparative usefulness (FR-3 optional,
"no separate verification required in v1"), FR-10 (distributional head), and the
Step-7 MCMC-vs-NN comparison (out of scope).
