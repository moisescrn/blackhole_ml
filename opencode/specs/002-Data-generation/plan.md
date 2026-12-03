# Plan 002 — Data Generation

Status: implemented

Covers FR-1 … FR-15 and NFR-1 … NFR-5 of `spec.md`. Only the WHAT/HOW of the
prior sampler, the Gaussian angle-noise model, the SQLite + `.npy` storage, and
the seeded train/val/test split. Blur/partial occlusion, inference, and the
Step-3 validation are out of scope (per the spec).

Conventions that apply throughout (from `AGENTS.md` + `pyproject.toml`):
`camelCase` functions, `PascalCase` classes, Hungarian notation for variables,
type hints on every argument and `->` return, ruff with line-length 85 and
double quotes, short precise comments with no spec/FR/task references, English
only. The forward model (`metric.py`) is imported as-is; `shadow.py` gained an
authorised `project=False` flag to return angles only (Spec 001 FR-9/FR-10).
The inner path (N boundaries, N×points noise) is fully vectorized
(NFR-3); only the rare reject/retry paths may touch individual rows. No new
dependency: `sqlite3` (stdlib) + numpy only (NFR-2).

## 1. Files and responsibilities

Mapping to EXISTING modules (import only, no edit):

- `src/knn_shadow/metric.py` — imported for `R_O_FACTOR` and `delta` (used to
  build the admissibility mask via `Δ(r_O) > 0`), and `validateParametersBatch`
  (used by tests to confirm the sampler emits only admissible sets).
- `src/knn_shadow/shadow.py` — imported for `shadowBoundaryBatch` (the single
  vectorized forward-model call, called with `project=False`, FR-9/NFR-3) and
  `stereographicProjection` (the single `(x, y)` projection, applied in
  `applyNoise`, FR-7).

Modules this spec FILLS (currently one-line placeholders):

- `src/knn_shadow/noise.py` — the Gaussian angle-noise model.
  - `applyNoise(arrAngles, fSigma, rng)`: additive Gaussian on `(θ, ψ)` with a
    single dataset-level `σ`, `θ'` un-clamped, `ψ` wrapped to `[0, 2π)`, `(x, y)`
    computed via the stereographic projection (the pipeline's single projection),
    `r_p` untouched, `σ = 0` draws no noise but still projects. Covers FR-6,
    FR-7, FR-8, FR-13.
- `src/knn_shadow/data_generation.py` — prior, dataset assembly, storage, split.
  - Seed topology `_makeRngs` (FR-3), mixture prior sampler `sampleParameters`
    (FR-1, FR-2, FR-4, FR-5), boundary computation with retry `_computeBoundaries`
    (FR-9), split `splitAssign` (FR-12), storage `storeDataset` / `loadDataset`
    (FR-10, FR-11, NFR-5), and the top-level `generateDataset` driver.

NEW files proposed (test files only, allowed by NFR-2 — no source/script file,
so no approval needed for the source tree):

- `tests/test_noise.py` — FR-6, FR-7, FR-8, FR-13, NFR-1 (noise reproducibility).
- `tests/test_data_generation.py` — FR-1 … FR-5, FR-9 … FR-15, NFR-1, NFR-3,
  NFR-4, NFR-5 (sampler, split, storage round-trip, end-to-end reproducibility).

## 2. Pure functions

All arrays are `numpy.typing.NDArray[np.float64]` unless noted; scalars are
`float` / `int`. Functions that draw from an explicit `rng` argument are
deterministic for a fixed `rng` (no global state, no hidden randomness — the
randomness enters only through the passed generator). `storeDataset`,
`loadDataset`, `generateDataset` are impure (I/O).

`noise.py`
```python
def applyNoise(
    arrAngles: NDArray[np.float64],     # (N, 2nR−2, 3), cols (θ, ψ, r_p)
    fSigma: float,
    rng: np.random.Generator,
) -> NDArray[np.float64]                # (N, 2nR−2, 5), cols (x, y, θ', ψ', r_p)
```

`data_generation.py`
```python
# seed topology: master seed → SeedSequence.spawn(3) → three independent rngs
def _makeRngs(iSeed: int) -> tuple[np.random.Generator, np.random.Generator, np.random.Generator]

# near-singular atom (k ∈ {0,1,2,3} → {−,+}·a_max/1000, {−,+}·999·a_max/1000)
def _nearSpin(fAMax: NDArray[np.float64], kArr: NDArray[np.int64]) -> NDArray[np.float64]

# FR-4 safety net: a=0 → +a_max/1000; a=±a_max → ±999·a_max/1000 (vectorized, defensive)
def _safetyNetSpin(aArr: NDArray[np.float64], fAMaxArr: NDArray[np.float64]) -> NDArray[np.float64]

# boolean admissibility mask (mirrors validateParametersBatch but returns a mask)
def _admissibleMask(mArr, QArr, aArr, lArr) -> NDArray[np.bool_]

# homogeneous-group reject-and-resample (bNear=True → near-singular spins)
def _sampleGroup(iWant: int, bNear: bool, rng: np.random.Generator) -> NDArray[np.float64]  # (iWant, 4)

# mixture prior: uniform group + near group (FR-1/FR-5 count rule)
def sampleParameters(
    iN: int, fPNear: float, rng: np.random.Generator,
) -> tuple[NDArray[np.float64], NDArray[np.bool_]]   # (arrParams (N,4), arrIsNear (N,))

# forward model (project=False) + FR-9 retry (resamples RuntimeError rows)
def _computeBoundaries(
    arrParams: NDArray[np.float64], arrIsNear: NDArray[np.bool_],
    iNR: int, fPNear: float, rngSampler: np.random.Generator,
) -> NDArray[np.float64]                              # (N, 2nR−2, 3) angles

# parse the row indices out of a Spec-001 RuntimeError message ("row(s) [i, j, ...]")
def _parseFailedRows(fErr: RuntimeError) -> NDArray[np.int64]

# seeded permutation split → per-sample label 0/1/2 (train/val/test) via splitFrac
def splitAssign(
    iN: int, rng: np.random.Generator,
    splitFrac: Sequence[float] = (0.8, 0.1, 0.1),
) -> NDArray[np.int64]                                   # (N,)

# write SQLite metadata + single .npy; refuse overwrite unless bOverwrite (NFR-5)
def storeDataset(
    sOutDir: str, arrParams: NDArray[np.float64], arrBoundary: NDArray[np.float64],
    arrSplit: NDArray[np.int64], iSeed: int, fSigma: float, iNR: int, fPNear: float,
    bOverwrite: bool,
) -> tuple[str, str]                                  # (sDbPath, sNpyPath)

# reload a dataset: params, boundary, split labels, config (round-trip support)
def loadDataset(
    sDbPath: str, sNpyPath: str,
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.int64], dict]

# validate nR≥3, σ≥0, 0≤pNear≤1, splitFrac (sum≈1, non-negative) → ValueError
def _validateConfig(
    iN: int, iNR: int, fSigma: float, fPNear: float,
    splitFrac: Sequence[float],
) -> None

# top-level driver
def generateDataset(
    iN: int, fSigma: float, iNR: int = 128, fPNear: float = 0.05,
    iSeed: int = 0, sOutDir: str = "dataset", bOverwrite: bool = False,
    splitFrac: Sequence[float] = (0.8, 0.1, 0.1),
) -> tuple[str, str]                                  # (sDbPath, sNpyPath)
```

## 3. Algorithm in pseudocode

### 3.1 Seed topology (FR-3)
```
fRootSeq  = np.random.SeedSequence(iSeed)
arrChild  = fRootSeq.spawn(3)               # 3 independent child streams
rngSampler = np.random.default_rng(arrChild[0])   # parameters
rngNoise   = np.random.default_rng(arrChild[1])   # noise
rngSplit   = np.random.default_rng(arrChild[2])   # split
```
Same `iSeed` + config → bit-identical streams → bit-identical dataset (FR-15,
NFR-1). The three streams are independent, so the noise and split draws are
unaffected by how many candidates the sampler rejects.

### 3.2 Mixture prior with vectorized reject-and-resample (FR-1, FR-2, FR-4, FR-5)
```
sampleParameters(iN, fPNear, rng):
    iNNear    = max(1, round(fPNear * iN))      # FR-5 count rule
    iNUniform = iN - iNNear
    arrUniform = _sampleGroup(iNUniform, False, rng)
    arrNear    = _sampleGroup(iNNear,   True,  rng)
    arrParams  = concat([arrUniform, arrNear], axis=0)      # (iN, 4) cols (m,Q,a,l)
    arrIsNear  = concat([zeros(iNUniform,bool), ones(iNNear,bool)])
    return arrParams, arrIsNear

_sampleGroup(iWant, bNear, rng):
    arrOut = empty((0,4))
    while arrOut.shape[0] < iWant:             # loop over *chunks*, never per sample
        iNeed = iWant - arrOut.shape[0]
        iCand = ceil(1.5 * iNeed) + 32         # surplus absorbs rejection
        mArr   = exp(rng.uniform(log 0.5, log 5, iCand))       # log-uniform [0.5,5]
        QArr   = rng.uniform(-1, 1, iCand)                     # absolute length
        lArr   = rng.uniform(-2, 2, iCand)                     # absolute length
        fAMaxSq = mArr**2 + lArr**2 - QArr**2
        fAMaxSafe = sqrt(maximum(fAMaxSq, 0.0))    # guard: never feed nan to rng
        if bNear:
            kArr = rng.integers(0, 4, iCand)      # 4 atoms uniformly
            aArr = _nearSpin(fAMaxSafe, kArr)
        else:
            aArr = rng.uniform(-fAMaxSafe, fAMaxSafe)          # per-candidate bound
            aArr = _safetyNetSpin(aArr, fAMaxSafe)             # FR-4 net (defensive)
        bOk = _admissibleMask(mArr, QArr, aArr, lArr)          # fAMaxSq>0 & Δ(r_O)>0
        arrOk = stack([mArr, QArr, aArr, lArr], axis=1)[bOk][:iNeed]
        arrOut = concat([arrOut, arrOk], axis=0)
    return arrOut
```
- `_admissibleMask` = `(m>0) & (fAMaxSq>0) & (a²≤fAMaxSq) & (a≠0) &
  (|a|≠a_max) & (Δ(r_O)>0)`, with `Δ(r_O)` from `metric.delta(R_O_FACTOR·m, …)`.
  By construction `a²≤a_max²` and `a∉{0, ±a_max}` are almost surely true; the
  real rejections are `a_max²≤0` and `Δ(r_O)≤0` (the latter ≈0.001%, verified
  by an injected test). Rejection therefore cannot drain the near group: a
  rejected near candidate is redrawn within the near group (FR-5).
- `_nearSpin`: `mag = a_max/1000` for `k∈{0,1}`, `999·a_max/1000` for
  `k∈{2,3}`; sign `−` for even `k`, `+` for odd `k`.
- `_safetyNetSpin`: `a==0 → a_max/1000`; `a==a_max → 999·a_max/1000`;
  `a==−a_max → −999·a_max/1000`. Verified by direct injection (FR-4), not by
  random draws (measure-zero events).

### 3.3 Boundary + FR-9 retry (FR-9, NFR-3)
```
_computeBoundaries(arrParams, arrIsNear, iNR, fPNear, rngSampler):
    arrCur = arrParams.copy()
    for iAttempt in range(10):                 # bounded retry, rare path
        try:
            return shadowBoundaryBatch(arrCur, iNR, project=False)  # (N,2nR−2,3), no per-row loop
        except RuntimeError as fErr:
            idxBad = _parseFailedRows(fErr)              # (k,) row positions
            arrCur[idxBadNear] = _sampleGroup(len(idxBadNear), True,  rngSampler)
            arrCur[idxBadUnif] = _sampleGroup(len(idxBadUnif), False, rngSampler)
            # idxBadNear/idxBadUnif = idxBad split by arrIsNear (near rows stay near)
    raise RuntimeError(f"Forward model failed after 10 retries for rows {idxBad}.")
```
`_parseFailedRows` extracts the indices from Spec 001's deterministic message
`"… row(s) [0, 3, 7] …"` (both raise sites share the `row(s) [...]` shape), so no
change to `shadow.py` is needed. The per-row Python loop appears only in this
rare retry path, never in the main computation (NFR-3).

### 3.4 Gaussian angle noise (FR-6, FR-7, FR-8, FR-13, NFR-3)
```
applyNoise(arrAngles, fSigma, rng):
    th = arrAngles[..., 0]; psi = arrAngles[..., 1]; rp = arrAngles[..., 2]
    if fSigma == 0.0:
        x = −2·tan(th/2)·sin(psi);  y = −2·tan(th/2)·cos(psi)   # no noise draws
        return stack([x, y, th, psi, rp], axis=−1)              # (N,2nR−2,5)
    arrEps = rng.normal(0.0, fSigma, size=(N, 2nR−2, 2))  # one stream, vectorized
    thN  = th + arrEps[..., 0]                            # θ' un-clamped
    psiN = np.mod(psi + arrEps[..., 1], 2π)               # wrap [0, 2π)
    xN = −2·tan(thN/2)·sin(psiN);  yN = −2·tan(thN/2)·cos(psiN)  # single projection
    return stack([xN, yN, thN, psiN, rp], axis=−1)        # r_p (col 4) untouched
```
`ψ` wrapped before projection is equivalent (sin/cos are 2π-periodic); `θ'` is
stored exactly as `θ+ε` (no clamp) and may leave `[0, π/2]` (FR-7). `σ=0`
consumes no noise draws but still performs the single projection, so the output
is always `(N, 2nR−2, 5)`.

### 3.5 Split (FR-12)
```
splitAssign(iN, rng, splitFrac):
    if abs(sum(splitFrac) − 1.0) > 1e-9: raise ValueError      # sum ≈ 1
    if any(f < 0 for f in splitFrac):  raise ValueError        # non-negative
    iTrain = floor(splitFrac[0]·iN); iVal = floor(splitFrac[1]·iN)
    iTest = iN − iTrain − iVal
    if iTrain < 1 or iVal < 1 or iTest < 1: raise ValueError   # each subset non-empty
    arrPerm = rng.permutation(iN)
    arrSplit = empty(iN, int64)
    arrSplit[arrPerm[:iTrain]]           = 0   # train
    arrSplit[arrPerm[iTrain:iTrain+iVal]]= 1   # val
    arrSplit[arrPerm[iTrain+iVal:]]      = 2   # test (gets the remainder)
    return arrSplit
```
`arrSplit` is indexed by sample id `i`; disjoint subsets jointly cover `[0, N)`.

### 3.6 Storage (FR-10, FR-11, NFR-5)
```
storeDataset(sOutDir, arrParams, arrBoundary, arrSplit, iSeed, fSigma, iNR, fPNear, bOverwrite):
    makedirs(sOutDir, exist_ok=True)
    sDbPath  = join(sOutDir, "dataset.db")
    sNpyPath = join(sOutDir, "shadows.npy")
    if not bOverwrite and (exists(sDbPath) or exists(sNpyPath)): raise FileExistsError(...)
    np.save(sNpyPath, arrBoundary.astype(float64))        # (N, 2nR−2, 5), cols (x,y,θ,ψ,r_p)
    CREATE TABLE samples (
        id    INTEGER PRIMARY KEY,      -- row index i ∈ [0, N), links to arrBoundary[i]
        m     REAL NOT NULL,  Q REAL NOT NULL,  a REAL NOT NULL,  l REAL NOT NULL,
        split TEXT NOT NULL,            -- 'train' | 'val' | 'test'
        seed  INTEGER NOT NULL,  N INTEGER NOT NULL,  sigma REAL NOT NULL,
        N_r   INTEGER NOT NULL,  pNear REAL NOT NULL
    )
    executemany(INSERT ...) for every sample (split mapped 0→train, 1→val, 2→test)
    commit; return sDbPath, sNpyPath
```
One `.npy` per dataset; the per-sample identifier is the row index `i`, which is
also the SQLite `id` and the `.npy` slice `arrBoundary[i]` (FR-10, FR-11).

### 3.7 Driver (FR-14, FR-15, NFR-5)
```
generateDataset(iN, fSigma, iNR, fPNear, iSeed, sOutDir, bOverwrite, splitFrac):
    _validateConfig(iN, iNR, fSigma, fPNear, splitFrac)   # nR≥3, σ≥0, 0≤pNear≤1, splitFrac sum≈1 & ≥0 → ValueError
    (check overwrite up front: fail fast, before any sampling)
    rngSampler, rngNoise, rngSplit = _makeRngs(iSeed)
    arrParams, arrIsNear = sampleParameters(iN, fPNear, rngSampler)
    arrAngles   = _computeBoundaries(arrParams, arrIsNear, iNR, fPNear, rngSampler)  # (N,2nR−2,3)
    arrBoundary = applyNoise(arrAngles, fSigma, rngNoise)                             # (N,2nR−2,5)
    arrSplit    = splitAssign(iN, rngSplit, splitFrac)
    return storeDataset(sOutDir, arrParams, arrBoundary, arrSplit, iSeed, fSigma, iNR, fPNear, bOverwrite)
```

## 4. Interface

```python
# noise model: (N, 2nR−2, 3) → (N, 2nR−2, 5), cols (θ,ψ,r_p) → (x,y,θ',ψ',r_p)
applyNoise(arrAngles: NDArray, fSigma: float, rng: Generator) -> NDArray

# prior sampler: → (arrParams (N,4) cols (m,Q,a,l), arrIsNear (N,) bool)
sampleParameters(iN: int, fPNear: float, rng: Generator) -> tuple[NDArray, NDArray]

# split: → arrSplit (N,) in {0,1,2} = train/val/test
splitAssign(iN: int, rng: Generator, splitFrac: Sequence[float] = (0.8, 0.1, 0.1)) -> NDArray

# storage / reload
storeDataset(sOutDir, arrParams, arrBoundary, arrSplit, iSeed, fSigma, iNR, fPNear, bOverwrite) -> (sDbPath, sNpyPath)
loadDataset(sDbPath, sNpyPath) -> (arrParams, arrBoundary, arrSplit, cfgDict)

# top level
generateDataset(iN, fSigma, iNR=128, fPNear=0.05, iSeed=0, sOutDir="dataset", bOverwrite=False, splitFrac=(0.8, 0.1, 0.1)) -> (sDbPath, sNpyPath)
```

- Column order everywhere: parameters `(m, Q, a, l)`; boundary `(x, y, θ, ψ, r_p)`.
- `θ`, `ψ` in radians; `(x, y)` dimensionless; `r_p` in units of `m`.
- Error contract:
  - `ValueError`: `N_r < 3` (FR-14), `σ < 0` (FR-6),
    `pNear` outside `[0, 1]` (defensive; prevents `nNear > N`), and an invalid
    `splitFrac` (FR-12): the three fractions do not sum to 1, any fraction is
    negative, or a subset would be empty for the given `N`.
  - `FileExistsError`: writing to an existing `dataset.db` or `shadows.npy`
    without `bOverwrite=True` (NFR-5). Checked up front, before any sampling.
  - `RuntimeError`: forward-model retry exhaustion after 10 attempts (FR-9),
    message names the remaining failing rows.

## 5. Decisions, justified with rejected alternatives

- **D1 — Vectorized reject-and-resample (surplus chunks) vs per-sample loop.**
  Draw a surplus (`1.5·need + 32`) of candidates in one shot, filter with a
  boolean admissibility mask, take the first `need`, loop only over *chunks*
  until the group is full. Rejected: a per-sample `while` loop that draws and
  validates one set at a time (violates constitution principle 5 "minimize
  loops"; the surplus-chunk loop amortizes the rejection and stays vectorized
  over candidates). Rejected: a single oversized one-shot pool (rejection rate
  is data-dependent, so a fixed pool cannot guarantee `N` valid sets).
- **D2 — SQLite (stdlib) + a single `.npy` vs Parquet/Arrow.**
  FR-10 demands a *queryable relational* store; `sqlite3` is stdlib (no new
  dependency, NFR-2) and gives `SELECT … WHERE split='test' AND sigma<0.1`
  directly. The bulk float64 shadow array is written with `np.save` for exact
  bit-for-bit reload. Rejected: Parquet/pandas (new dependency), HDF5/h5py (new
  dependency + complexity), and CSV (lossy/slow for a 5-column × 254-point × N
  numeric blob, and no exact binary round-trip).
- **D3 — Mixture prior via two homogeneous groups + FR-5 count rule vs
  per-sample Bernoulli.** The mixture is implemented as exactly `nNear =
  max(1, round(pNear·N))` near-singular samples and `nUniform = N − nNear`
  uniform samples, generated by two group samplers and concatenated (uniform
  group first, near group last). This makes the FR-5 guarantee structural: a
  rejected near draw is redrawn *inside* the near group, so rejection can never
  drain the near count. Rejected: per-sample Bernoulli `a` choice followed by a
  post-hoc count fix (the count would fluctuate ~Binomial(N, pNear) and
  rejections would silently erode the near group). Rejected: shuffling the
  concatenation — the FR-12 split permutation already re-randomizes assignment
  for consumers, and skipping the shuffle keeps `arrIsNear` trivially
  recoverable from position and the retry bookkeeping simple, with no
  correctness loss.
- **D4 — One monolithic `.npy` `(N, 2N_r−2, 5)` vs per-sample files.** A single
  array matches FR-11 verbatim, is one `np.save`/`np.load` (fast, exact), and
  the row index `i` is the natural link to the SQLite `id`. Rejected: one file
  per sample (filesystem overhead, harder to stream into a torch/numpy loader),
  and storing a separate noiseless array (FR-11 forbids it: noiseless = `σ=0`).
- **D5 — FR-9 retry identifies rows by parsing the RuntimeError message vs
  per-row probing or editing `shadow.py`.** `shadowBoundaryBatch` raises (it
  does not return per-row status), and Spec 001's two raise sites both emit
  `"… row(s) [i, j, …] …"`, so `_parseFailedRows` extracts the failing indices
  and the sampler resamples exactly those rows (preserving near/uniform). This
  is efficient and touches only `data_generation.py`. Rejected: re-running the
  batch row-by-row to isolate failures (Python loop over N samples in the
  failure path); rejected: modifying `shadow.py` to return a status mask
  (out of scope — the forward model is imported as-is per this plan).
- **D6 — Single denormalized SQLite `samples` table vs a config + samples
  split.** The dataset-level fields (`seed, N, sigma, N_r, pNear`) are repeated
  per row, matching FR-10's "for every sample, its metadata …" and keeping
  every row self-describing and directly queryable. Rejected: a separate
  `config` singleton table (over-engineering for one dataset per `.db`, and it
  would force a join for every downstream reload).
- **D7 — `σ = 0` bypasses noise without drawing from the noise stream.**
  FR-13 wants the exact raw boundary; skipping the draw also keeps the noise
  stream untouched in noiseless mode. Rejected: drawing zero-variance noise and
  adding it (needlessly consumes the stream and can introduce `-0.0`/`NaN`
  edge cases in `tan(θ/2)` for nothing). With the forward model now returning
  angles only (`project=False`), the `σ = 0` path still applies the single
  stereographic projection so the stored array remains `(N, 2nR−2, 5)`.

## 6. Test strategy (pytest, `uv run pytest`)

Tests-first per task (write the failing test, implement, then green). Column in
brackets = the FR/NFR each test covers.

`tests/test_noise.py`
- `σ = 0` draws no noise and returns a 5-column array whose `(x, y)` equal the
  stereographic projection of the input `(θ, ψ)` and whose `r_p` (column 4)
  equals the input `r_p`; the noise stream is untouched. [FR-13]
- `σ < 0` raises `ValueError`. [FR-6]
- Statistical check with a large synthetic boundary and fixed seed: the
  θ/ψ residuals `θ'−θ`, `ψ'−ψ` (unwrapped) have mean ≈ 0 and std ≈ σ. [FR-6]
- `r_p` column is never noised: `arrOut[..., 4] == arrAngles[..., 2]`. [FR-6]
- `(x, y)` computed exactly: `x == −2·tan(θ'/2)·sin(ψ')`,
  `y == −2·tan(θ'/2)·cos(ψ')` using the stored noisy angles. [FR-7]
- `ψ` wrapped into `[0, 2π)`; `θ'` stored un-clamped — inject a `θ` near `π/2`
  and a large `σ` so `θ'` leaves `[0, π/2]`, and assert it is stored exactly
  `θ+ε` (no clamp). [FR-7]
- Same seed → identical noisy array; different seed → different array. [FR-8,
  NFR-1]
- Output shape `(N, 2nR−2, 5)` preserved. [FR-11 support]

`tests/test_data_generation.py`
- `sampleParameters`: shape `(N, 4)`, column order `(m, Q, a, l)`; `m ∈ [0.5,5]`
  and `log m` near-uniform; `Q ∈ [−1,1]`, `l ∈ [−2,2]` (absolute lengths, not
  fractions of `m`). [FR-1, FR-2]
- Near count == `max(1, round(pNear·N))`, `nUniform = N − nNear`; every near
  spin is exactly one of `{±a_max/1000, ±999·a_max/1000}` with `a_max` from its
  own `m,Q,l`; every uniform spin satisfies `|a| < a_max`. [FR-5]
- Every returned set is admissible: `validateParametersBatch(arrParams)` does
  not raise. [FR-1, FR-2]
- FR-4 safety net by injection: `_safetyNetSpin` maps `0→a_max/1000`,
  `+a_max→999·a_max/1000`, `−a_max→−999·a_max/1000`; and the near atoms are
  never `0` or `±a_max`. [FR-4]
- Rejection does not drain the near group: monkeypatch the sampler RNG (or feed
  a constructed `Δ(r_O) ≤ 0` and `a_max² ≤ 0` case through `_admissibleMask`)
  and assert the near count stays `nNear` and all near samples stay near atoms.
  [FR-1, FR-5] — this is the injected `Δ(r_O) ≤ 0` case FR-1 requires.
- `_admissibleMask` flags the constructed inadmissible rows (`m=1,Q=2,l=0` →
  `a_max² ≤ 0`; large `|l|` → `Δ(r_O) ≤ 0`) and passes a known-good set. [FR-1]
- Same seed → bit-identical `sampleParameters` output; different seed →
  different. [FR-3, FR-15, NFR-1]
- FR-9 retry: monkeypatch `shadowBoundaryBatch` to raise
  `RuntimeError("… row(s) [0, 2] …")` once then succeed; assert the retried
  output is returned, only those rows are resampled (others unchanged), near
  rows stay near, and that >10 consecutive failures raise with the failing rows
  named. [FR-9]
- `splitAssign`: an invalid `splitFrac` (sum ≠ 1, any fraction negative, or a
  subset empty for the given `N`) raises `ValueError`; for a valid `splitFrac`
  the three subsets are disjoint, jointly cover `[0, N)`, and have sizes
  `floor(splitFrac[0]·N) / floor(splitFrac[1]·N) / N − …` (checked for the
  default `(0.8, 0.1, 0.1)` and a custom e.g. `(0.5, 0.3, 0.2)`); same seed →
  same labels. [FR-12]
- Storage round-trip (tmp_path): generate `N=12` dataset; `loadDataset` returns
  params equal to the input, boundary bit-identical to `np.load`, split labels
  matching, config `{seed, N, sigma, N_r, pNear}` matching. [FR-10, FR-11]
- `.npy` dtype float64 and shape `(N, 2·N_r−2, 5)` with column order
  `(x,y,θ,ψ,r_p)`. [FR-11]
- Overwrite refusal: second `generateDataset` to the same `sOutDir` without
  `bOverwrite` raises `FileExistsError`; with `bOverwrite=True` succeeds and
  never corrupts the earlier files. [NFR-5]
- `N_r < 3` raises `ValueError`; `σ < 0` and an invalid `splitFrac` raise before
  any file is written. [FR-14, FR-6, FR-12]
- End-to-end reproducibility: two `generateDataset` calls with the same seed
  produce byte-identical `shadows.npy` and row-identical `dataset.db`; the
  `σ=0` boundary equals the forward model's own projected boundary (the single
  projection applied to `shadowBoundaryBatch(arrParams, project=False)`). [FR-15,
  FR-13, NFR-1, NFR-3]

Not automated here: nothing — blur/occlusion, inference, and Step-3 validation
are explicitly out of scope and deferred.
