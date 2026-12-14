# Plan 003 — Bayesian baseline

Status: implemented

Covers FR-1 … FR-12 (incl. FR-11a/11b) and NFR-1 … NFR-4 of `spec.md`. Only the
WHAT/HOW of the angle-space Gaussian log-likelihood, the flat proper prior, the
emcee vectorized sampler, the convergence diagnostics (τ, R-hat), the corner
plot, and the folded consistency check. The neural estimator (Step 6) and the
Step-3 validation are out of scope.

Conventions that apply throughout (from `AGENTS.md` + `pyproject.toml`):
`camelCase` functions, Hungarian notation for variables, type hints on every
argument and `->` return, ruff with line-length 85 and double quotes, short
precise comments with no spec/FR/task references, English only. The forward
model (`shadow.py`), the noise model (`noise.py`) and the dataset loader
(`data_generation.py`) are imported as-is. The inner path is fully vectorized
over the `2·N_r − 2` boundary points (no Python loop over points) and, via
emcee's vectorized mode, over the walkers (no Python loop over walkers); the
only Python loops are (a) the walker-init chunk loop, (b) the rare
`RuntimeError` retry loop, and (c) the `nChains` loop for R-hat (none of which
is the per-point/per-walker inner path). No new dependency: `emcee` and `corner`
are already declared in `pyproject.toml`; the sampler runs on CPU (NFR-1).

## 1. Files and responsibilities

Mapping to EXISTING modules (import only, no edit):

- `src/knn_shadow/shadow.py` — `shadowBoundaryBatch(arrParams, nR, project=False)`
  → `(B, 2·nR−2, 3)` columns `(θ, ψ, r_p)`, the single vectorized noiseless
  prediction used by the likelihood. It raises `ValueError` for invalid rows and
  `RuntimeError` (message `"… row(s) [i, j, …] …"`) for root-solve failures.
- `src/knn_shadow/metric.py` — `R_O_FACTOR` and `delta` (both already vectorized
  over array `Q/a/l`), used to build the prior's admissibility mask
  (`Δ(r_O) > 0`) exactly as `validateParametersBatch` does.
- `src/knn_shadow/data_generation.py` — `loadDataset` (FR-1 data ingestion) and
  `_parseFailedRows` (reused verbatim to parse the failing-row indices out of the
  forward-model `RuntimeError`, same as Spec 002's FR-9 retry).

Modules this spec FILLS:

- `inference/mcmc.py` — the whole Bayesian baseline (currently a one-line
  placeholder). Prior, likelihood, emcee vectorized sampling, diagnostics, corner
  plot, folded coverage, and the end-to-end `runBaseline` driver.

NEW files proposed (test file only, allowed by NFR-1 — no new source file, so no
approval needed for the source tree):

- `tests/test_mcmc.py` — FR-1 … FR-12 / NFR-2 … NFR-4 (likelihood, prior, row
  isolation, vectorized walker call, determinism, τ/R-hat, HDI/coverage, corner
  plot, end-to-end on a small synthetic dataset).

Import note: `inference/` is a namespace package at the project root; the test
file imports it with a two-line `sys.path` preamble adding the repo root
(`Path(__file__).resolve().parents[1]`), because the editable install only puts
`src/` (i.e. `knn_shadow`) on the path, not `inference/`. No `conftest.py` and no
`pyproject.toml` change (constitution principle 1 / "never touch config files").

## 2. Pure functions

All arrays are `numpy.typing.NDArray[np.float64]`; scalars are `float`/`int`.
`logPrior`, `logLikelihood`, `autocorrTime`, `rhat`, `hdi`, `foldedCoverage` are
pure (deterministic, no I/O, no global state). `computeNoiselessAngles`,
`runChain`, `runMCMC`, `cornerPlot`, `runBaseline` are impure (forward-model
call / RNG / file I/O). Parameter column order throughout: parameters
`(m, Q, a, l)`; boundary `(x, y, θ', ψ', r_p)`; inferred vector `(Q, a, l)`.

```python
# ---- likelihood / prior ----

# shortest angular separation to [−π, π): ((d + π) mod 2π) − π   [FR-2 ψ residual]
def _circDiff(arrD: NDArray) -> NDArray

# flat proper prior + admissibility: 0 inside, −∞ outside/inadmissible  [FR-4]
def logPrior(arrTheta: NDArray, fM: float) -> NDArray        # (B,3)→(B,)

# one vectorized forward-model call + RuntimeError row isolation          [FR-2]
def computeNoiselessAngles(
    arrParams: NDArray,   # (B,4) cols (m,Q,a,l), all admissible (precondition)
    iNR: int,
) -> tuple[NDArray, NDArray]      # (arrAngles (B,2nR−2,3), bBad (B,) bool; bad rows = NaN)

# Gaussian log-likelihood on the angles; bBad rows → −∞                    [FR-2, FR-3]
def logLikelihood(
    arrAngles: NDArray,   # (B,2nR−2,3) cols (θ,ψ,r_p)
    bBad: NDArray,        # (B,) bool
    arrObs: NDArray,      # (2nR−2,5) cols (x,y,θ',ψ',r_p); uses cols 2,3
    fSigma: float,
) -> NDArray                       # (B,)

# the emcee target: logPrior + logLikelihood, composed                      [FR-6]
def logProbability(
    arrTheta: NDArray,    # (B,3) cols (Q,a,l)
    arrObs: NDArray, fM: float, fSigma: float, iNR: int,
) -> NDArray                       # (B,)

# ---- sampling ----

# uniform-over-admissible-box walker init by chunked rejection (no truth)   [FR-7]
def _initWalkers(fM: float, iNW: int, rng: np.random.Generator) -> NDArray  # (nW,3)

# one emcee ensemble, vectorized, deterministic given iSeed                 [FR-5, FR-7]
def runChain(
    arrObs: NDArray, fM: float, fSigma: float, iNR: int,
    iSeed: int, iNW: int, iNSteps: int,
) -> NDArray                       # (nSteps, nW, 3)

# nChains independent chains + walker-mean reduction + diagnostics          [FR-8, FR-9]
def runMCMC(
    arrObs: NDArray, fM: float, fSigma: float, iNR: int,
    iSeed: int, iNW: int = 32, iNSteps: int = 5000, iBurnIn: int = 1000,
    iThin: int = 1, iNChains: int = 4,
) -> dict                          # see §4 result keys

# ---- diagnostics ----

# τ = max over 3 dims via emcee autocorr; AutocorrError → NaN              [FR-8]
def autocorrTime(arrEnsemble: NDArray) -> float      # (nEff,nW,3)→float (walker-aware)

# Gelman-Rubin PSRF across nChains walker-mean chains                       [FR-9]
def rhat(arrChainMeans: NDArray) -> NDArray          # (nChains,nEff,3)→(3,)

# 68% (or fCred) highest-density interval, sorted narrowest-interval        [FR-11a]
def hdi(arrSamples: NDArray, fCred: float = 0.68) -> tuple[float, float]

# folded |Q|,|l| + signed a coverage booleans at 68% HDI                    [FR-11a]
def foldedCoverage(
    arrSamplesQ: NDArray, arrSamplesL: NDArray, arrSamplesA: NDArray,
    fQTrue: float, fLTrue: float, fATrue: float, fCred: float = 0.68,
) -> dict                          # {"Q": bool, "l": bool, "a": bool}

# ---- output / driver ----

# corner plot of (Q,a,l) with ±Q_true, ±l_true, a_true overlaid, saved      [FR-10]
def cornerPlot(
    arrSamples: NDArray,   # (N,3) cols (Q,a,l)
    lstTruths: list,       # [[−Q, +Q], a_true, [−l, +l]]
    sOutPath: str,
) -> None

# load → sample → diagnostics → corner → coverage → report + artifacts      [FR-1, FR-12]
def runBaseline(
    sDbPath: str, sNpyPath: str,
    lstIdx: Sequence[int] | None = None,   # None → first 3 test samples
    iSeed: int = 0, iNW: int = 32, iNSteps: int = 5000, iBurnIn: int = 1000,
    iThin: int = 1, iNChains: int = 4,
    sOutDir: str | None = None,
) -> dict                          # report dict (also written to diagnostics.json)
```

## 3. Algorithm in pseudocode

### 3.1 Circular difference (FR-2)
```
_circDiff(d): return (d + π) mod 2π − π        # in [−π, π)
```
Used for the `ψ` residual only (`ψ` is 2π-periodic); the `θ` residual is the
plain difference `θ' − θ` (`θ'` un-clamped, used exactly as stored).

### 3.2 Prior (FR-4)
```
logPrior(arrTheta, fM):
    Q, a, l = arrTheta[:,0], arrTheta[:,1], arrTheta[:,2]
    aMaxSq = fM² + l² − Q²
    aMax   = sqrt(maximum(aMaxSq, 0.0))
    bBox   = (−1 ≤ Q ≤ 1) & (−2 ≤ l ≤ 2)          # flat box
    bSpin  = (aMaxSq > 0) & (a ≠ 0) & (|a| < aMax)  # spin valid, not singular
    bDeltaO = delta(R_O_FACTOR·fM, fM, Q, a, l) > 0  # observer outside horizon
    return where(bBox & bSpin & bDeltaO, 0.0, −∞)
```
`|a| < aMax` encodes both `|a| ≤ aMax` (prior bound) and `|a| ≠ aMax` (singular),
and `a ≠ 0` the other singular; together these mirror `validateParametersBatch`,
so a finite-prior row can never raise the forward model's `ValueError`.

### 3.3 Noiseless angles with row isolation (FR-2)
```
computeNoiselessAngles(arrParams, iNR):          # arrParams already admissible
    arrAngles = full((B, 2·iNR−2, 3), NaN)
    bBad = zeros(B, bool); work = arange(B)
    while work.size > 0:                          # loops only on RuntimeError events
        try:
            arrAngles[work] = shadowBoundaryBatch(arrParams[work], iNR, project=False)
            break
        except RuntimeError as e:
            idxBad = _parseFailedRows(e)          # indices into `work`
            bBad[work[idxBad]] = True
            work = delete(work, idxBad)           # retry only the good remainder
    return arrAngles, bBad
```
`_parseFailedRows` (imported from `data_generation.py`) reuses Spec 002's regex on
the `"row(s) [...]"` message; it parses the indices of the sub-batch actually
passed to `shadowBoundaryBatch`, so they are positions into `work`. One bad
proposal therefore marks only its own row(s) bad instead of aborting the step.

### 3.4 Log-likelihood (FR-2, FR-3)
```
logLikelihood(arrAngles, bBad, arrObs, fSigma):
    thObs = arrObs[:, 2]; psiObs = arrObs[:, 3]     # stored noisy (θ', ψ')
    th  = arrAngles[..., 0]; psi = arrAngles[..., 1]
    dTh  = thObs[None, :] − th                       # plain θ residual
    dPsi = _circDiff(psiObs[None, :] − psi)          # circular ψ residual
    sq   = dTh² + dPsi²
    logLike = −sq.sum(axis=1) / (2·fSigma²)          # (B,), constant dropped
    return where(bBad, −∞, logLike)
```
Additive constant dropped (`σ` fixed). No `r_p` is used; the observation and the
prediction are compared index-by-index on the shared `t = linspace(0, 1, N_r)`
grid (guaranteed by the identical `N_r` and branch ordering of Spec 001).

### 3.5 Log-probability (FR-6, composition)
```
logProbability(arrTheta, arrObs, fM, fSigma, iNR):
    arrLogPrior = logPrior(arrTheta, fM)
    bFinite = isfinite(arrLogPrior)
    out = full(B, −∞)
    if any(bFinite):
        arrParams = hstack([full(sum(bFinite), fM), arrTheta[bFinite]])  # (k,4) (m,Q,a,l)
        arrAngles, bBad = computeNoiselessAngles(arrParams, iNR)
        out[bFinite] = arrLogPrior[bFinite] + logLikelihood(arrAngles, bBad, arrObs, fSigma)
    return out
```
Inadmissible rows never reach the forward model (pre-filtered by `logPrior`);
root-failing rows are mapped to `−∞` (their `bBad` flag). Any non-finite
log-probability is treated as `−∞` by emcee's accept/reject.

### 3.6 Walker initialization (FR-7)
```
_initWalkers(fM, iNW, rng):
    out = empty((0,3))
    while out.shape[0] < iNW:                       # chunk loop, never per-walker
        need = iNW − out.shape[0]; cand = ceil(1.5·need) + 32
        Q = rng.uniform(−1, 1, cand); l = rng.uniform(−2, 2, cand)
        aMax = sqrt(maximum(fM² + l² − Q², 0))
        a = rng.uniform(−aMax, aMax)                # |a| ≤ aMax by construction
        a = where(a == 0, aMax/1000, a)             # safety net vs the a=0 atom
        theta = stack([Q, a, l], 1)
        ok = isfinite(logPrior(theta, fM))          # reject inadmissible starts
        out = concat([out, theta[ok][:need]], 0)
    return out
```
Uniform across the prior box, admissible subregion only (rejection of `−∞`
starts), no use of the truth.

### 3.7 emcee vectorized run (FR-5, FR-7)
```
runChain(arrObs, fM, fSigma, iNR, iSeed, iNW, iNSteps):
    rng = default_rng(iSeed)
    init = _initWalkers(fM, iNW, rng)
    sampler = emcee.EnsembleSampler(iNW, 3, logProbability, vectorize=True)
    np.random.seed(iSeed)                           # emcee proposal RNG (global)
    sampler.run_mcmc(init, iNSteps, progress=False)
    return sampler.get_chain()                      # (nSteps, nW, 3)
```
`vectorize=True` makes emcee call `logProbability` in batched half-ensemble
calls per step (one `(nW, 3)` init call, then `2 × (nW/2, 3)` per step) and
receive the corresponding log-probabilities back — no per-walker Python loop
(FR-5, NFR-2). Determinism: `_initWalkers` uses its own `Generator(iSeed)` and the
proposals use the global `np.random` reseeded per chain (see D6).

### 3.8 Multi-chain orchestration + diagnostics (FR-8, FR-9)
```
runMCMC(arrObs, fM, fSigma, iNR, iSeed, iNW, iNSteps, iBurnIn, iThin, iNChains):
    childSeeds = SeedSequence(iSeed).spawn(iNChains)
    chainMeans = []; flat = None
    for c in range(iNChains):
        chain = runChain(..., int(childSeeds[c].generate_state(1)[0]), ...)
        arrPost = chain[iBurnIn::iThin]             # (nEff, nW, 3) post-burn-in ensemble
        m = arrPost.mean(axis=1)                    # per-step mean of post-burn-in walkers
        chainMeans.append(m)                        # (nEff, 3)
        if c == 0: flat = arrPost.reshape(−1, 3)
    chainMeans = stack(chainMeans)                  # (nChains, nEff, 3)
    arrEnsemble = arrPost                           # (nEff, nW, 3), primary chain
    tau  = autocorrTime(arrEnsemble)                # max over 3 dims; NaN if undefined
    rhatV = rhat(chainMeans)                         # (3,); verdict uses max
    nEff = (iNSteps − iBurnIn) / tau  if isfinite(tau) else NaN
    converged = isfinite(tau) and max(rhatV) < 1.1 and tau < (iNSteps−iBurnIn)/50
    return {"samples": flat, "chainMeans": chainMeans, "tau": tau,
            "rhat": float(max(rhatV)), "rhatPerDim": rhatV, "nEff": nEff,
            "converged": converged}
```
Each independent run contributes ONE chain (the per-step mean of its post-burn-in
walkers); R-hat is computed across those ≥4 chains, never across the walkers of
one ensemble (FR-9).

### 3.9 τ and R-hat
```
autocorrTime(arrEnsemble):                          # (nEff, nW, 3) walker-aware, emcee default
    try:    return float(max(emcee.autocorr.integrated_time(arrEnsemble)))   # (3,)
    except emcee.autocorr.AutocorrError: return NaN                    # too short → not established

rhat(chains):                                       # chains (nChains, nEff, 3)
    # per dimension d (standard PSRF):
    W = mean over chains of within-chain sample variance
    B = (nEff/(nChains−1)) · Σ_c (mean_c − grandMean)²
    V = (nEff−1)/nEff · W + (nChains+1)/(nChains·nEff) · B
    return sqrt(V / W)                              # (3,)
```

### 3.10 68% HDI and folded coverage (FR-11a)
```
hdi(samples, fCred):
    s = sort(samples); n = s.size; k = max(1, floor(fCred·n))
    w = s[k−1:] − s[:n−k+1]                         # widths of all k-wide windows
    i = argmin(w)                                    # narrowest window
    return (s[i], s[i + k − 1])

foldedCoverage(Qs, Ls, As, QTrue, LTrue, ATrue, fCred):
    loQ, hiQ = hdi(|Qs|, fCred);  loL, hiL = hdi(|Ls|, fCred)
    loA, hiA = hdi(As, fCred)
    return {"Q": loQ ≤ |QTrue| ≤ hiQ, "l": loL ≤ |LTrue| ≤ hiL, "a": loA ≤ ATrue ≤ hiA}
```
Reported per shadow and per parameter; NOT an all-pass gate (FR-11a). `Q` and `l`
folded to magnitudes (4-fold sign degeneracy); `a` is signed.

### 3.11 Corner plot (FR-10, FR-11b)
```
cornerPlot(samples, lstTruths, sOutPath):
    fig = corner.corner(samples, labels=["Q", "a", "l"], truths=lstTruths,
                        show_titles=True, quantiles=[0.16, 0.5, 0.84])
    fig.savefig(sOutPath)
```
`lstTruths = [[−Q_true, +Q_true], a_true, [−l_true, +l_true]]` overlays both signs
of `Q` and `l` (4-fold degeneracy visible) and the signed `a`. The 2-D "1σ"
contour is corner's default `1 − e^{−1/2}` level (FR-11b, manual artifact). If
the installed corner version rejects a nested `truths` list, draw the extra lines
with `ax.axvline` over the returned figure instead (see D7).

### 3.12 End-to-end driver (FR-1, FR-12)
```
runBaseline(sDbPath, sNpyPath, lstIdx, iSeed, iNW, iNSteps, iBurnIn, iThin, iNChains, sOutDir):
    arrParams, arrBoundary, arrSplit, cfg = loadDataset(sDbPath, sNpyPath)
    fSigma = cfg["sigma"]; iNR = cfg["N_r"]
    if fSigma == 0: raise ValueError("σ must be > 0 …")            # noiseless → meaningless
    testIdx = where(arrSplit == 2)[0]
    if lstIdx is None:
        if testIdx.size < 3: raise ValueError("test split must contain ≥ 3 samples …")
        lstIdx = testIdx[:3].tolist()
    makedirs(sOutDir, exist_ok=True)
    reports = []
    for iIdx in lstIdx:
        fM, fQ, fA, fL = arrParams[iIdx]                           # (m,Q,a,l)
        arrObs = arrBoundary[iIdx]                                 # (2nR−2,5)
        res = runMCMC(arrObs, fM, fSigma, iNR, iSeed, iNW, iNSteps, iBurnIn, iThin, iNChains)
        cov = foldedCoverage(res["samples"][:,0], res["samples"][:,2], res["samples"][:,1],
                             fQ, fL, fA)
        cornerPlot(res["samples"], [[−fQ, +fQ], fA, [−fL, +fL]],
                   join(sOutDir, f"corner_{iIdx}.png"))
        reports.append({"index": iIdx, "true": {"m": fM, "Q": fQ, "a": fA, "l": fL},
                        "tau": res["tau"], "nEff": res["nEff"], "rhat": res["rhat"],
                        "converged": res["converged"], "coverage": cov,
                        "hdi": {...}})
    report = {"config": {… run config …}, "shadows": reports}
    write join(sOutDir, "diagnostics.json") = json.dumps(report, indent=2)
    return report
```
Named, assertable artifacts: `corner_{idx}.png` per shadow (truths are
per-shadow) and one `diagnostics.json` (FR-12).

## 4. Interface

```python
# the emcee vectorized target (also the public log-probability)
logProbability(arrTheta: NDArray, arrObs: NDArray, fM: float, fSigma: float, iNR: int) -> NDArray

# one ensemble / full multi-chain run
runChain(arrObs, fM, fSigma, iNR, iSeed, iNW, iNSteps) -> NDArray            # (nSteps,nW,3)
runMCMC(arrObs, fM, fSigma, iNR, iSeed, iNW=32, iNSteps=5000, iBurnIn=1000, iThin=1, iNChains=4) -> dict

# end-to-end driver
runBaseline(sDbPath, sNpyPath, lstIdx=None, iSeed=0, iNW=32, iNSteps=5000,
            iBurnIn=1000, iThin=1, iNChains=4, sOutDir=None) -> dict
```

`runMCMC` result keys: `samples` (primary chain flat post-burn-in `(N,3)`),
`chainMeans` (`(nChains,nEff,3)`), `tau`, `nEff`, `rhat` (scalar max),
`rhatPerDim`, `converged`. `runBaseline` report keys: `config` and `shadows`
(list of per-shadow dicts with `index`, `true`, `tau`, `nEff`, `rhat`,
`converged`, `coverage`, `hdi`), also written to `diagnostics.json`.

Error contract:

- `ValueError`: `σ = 0` (noiseless shadow → degenerate spike, consistency check
  meaningless; FR "raise or warn and not proceed"); test split has < 3 samples
  and `lstIdx` is `None` (FR-12); invalid `nChains < 4` (defensive, R-hat needs
  ≥4 independent chains).
- Invalid/root-failing proposals do NOT raise: they return `−∞` from
  `logProbability` (FR-2/FR-4). Any non-finite log-probability is treated as
  `−∞` (edge case "boundary of prior support").

## 5. Decisions, justified with rejected alternatives

- **D1 — Angle-space likelihood vs plane `(x, y)` likelihood.** The likelihood is
  a Gaussian on the sky angles `(θ, ψ)` (FR-2 verbatim), with the circular `ψ`
  residual and the plain `θ` residual, using the stored noisy `(θ', ψ')` (columns
  2, 3). Rejected: a Gaussian on the projected plane coordinates `(x, y)` — it
  would be a nonlinear, non-Gaussian re-mapping of the noise, the noise model of
  Spec 002 is defined on the angles, and the spec fixes `σ` as an angle std-dev.
  Rejected: re-clamping the observed `θ'` into `[0, π/2]` — the spec stores it
  un-clamped and requires it be used exactly as stored.
- **D2 — Row isolation = mask (pre-filter) + parse (root failures).** Inadmissible
  proposals are pre-filtered by `logPrior` (a cheap analytic mask) so they never
  reach `shadowBoundaryBatch`; root-failing rows (an otherwise-admissible set that
  fails the photon-orbit solve) are isolated by parsing `_parseFailedRows` from
  the `RuntimeError` and re-running the surviving sub-batch, mapping the bad rows
  to `−∞`. Rejected: probing rows one-by-one (Python loop over walkers/rows in the
  failure path); rejected: editing `shadow.py` to return a per-row status mask
  (out of scope — the forward model is imported as-is); rejected: letting the
  exception propagate (one bad proposal would abort a whole vectorized step).
  The coupling `finite logPrior ⟹ validateParametersBatch passes` is guarded by
  an explicit test.
- **D3 — 68% HDI by sorted narrowest-interval vs percentile interval.** The HDI is
  the narrowest contiguous window holding `⌊0.68·N⌋` sorted samples. Rejected:
  the central 68% percentile interval `[q16, q84]` — for a bimodal/skewed
  marginal (which the 4-fold `Q`/`l` degeneracy produces) it is wider and can
  include a low-density trough, so it is not a highest-density interval; and a
  kernel-density or `arviz` HDI (new dependency, violates NFR-1). The sorted
  narrowest-interval is O(N log N), dependency-free, and exact for the folded
  `|Q|`, `|l|` marginals too.
- **D4 — R-hat on the per-step mean of post-burn-in walkers (one chain per run).**
  Each independent emcee run contributes ONE scalar chain — the per-step mean of
  its post-burn-in walkers — and R-hat compares between-chain vs within-chain
  variance across ≥4 such chains (FR-9 verbatim). Rejected: computing R-hat
  across the walkers of a single ensemble (walkers of one ensemble are not
  independent — they interact through the stretch-move proposals — and would
  give a spuriously low PSRF); rejected: pooling all walkers of all chains into
  one stream (loses the between-chain signal R-hat exists to measure).
- **D5 — CPU-only emcee vectorized mode, batched half-ensemble calls per step.**
  The log-probability is handed to `EnsembleSampler(..., vectorize=True)` so emcee
  evaluates the ensemble in batched calls: one `(nW,3)` call at initialization
  and `2 × (nW/2, 3)` calls per step (its red/blue split), all with no per-walker
  Python loop (FR-5, NFR-2); the likelihood itself is vectorized over the
  `2·N_r−2` points (NFR-2). Rejected: per-walker `vectorize=False` (Python loop
  over 32 walkers per step, exactly what the spec forbids); rejected: GPU/JIT
  acceleration (torch is CPU-only here; the inner path is already large-array
  NumPy work — Spec 001's benchmark showed JIT cannot beat it).
- **D6 — Determinism via a per-chain `np.random.seed` before `run_mcmc`, plus a
  dedicated `Generator` for walker init.** Walkers are initialized from
  `np.random.default_rng(iSeed)` (own stream, deterministic), and emcee's proposal
  RNG (the global `np.random`) is reseeded with `iSeed` immediately before
  `run_mcmc`. Rejected: a custom seeded `StretchMove`/`RedBlueMove` with an
  injected RNG — the public move API draws from `np.random` and a seed argument is
  not reliably available across emcee versions; the global-seed idiom is the
  standard, minimal way to satisfy FR-7/NFR-4, and the initialization uses a
  separate generator so the two streams cannot interfere.
- **D7 — Corner truth overlay via per-dimension truth list, with an axvline
  fallback.** `corner.corner(..., truths=[[−Q, +Q], a, [−l, +l]])` draws both sign
  modes of `Q` and `l`. Rejected: a single signed truth per parameter (hides the
  4-fold degeneracy FR-10 requires making visible). If the installed `corner`
  rejects nested lists, the extra lines are drawn manually with `ax.axvline` over
  the returned figure — a cosmetic fallback, not a behavior change.
- **D8 — `autocorrTime` wraps `emcee.autocorr.integrated_time` (the spec's
  "get_autocorr_time").** The public emcee API exposes `integrated_time` (returning
  per-dimension τ) and raises `AutocorrError` when the chain is too short; the
  wrapper takes the max over the 3 dimensions and maps the error to `NaN`
  ("convergence not established", FR-8). The ensemble is passed as a 3-D
  `(steps, walkers, dims)` array, so emcee's default (`has_walkers=True`) averages
  each walker's autocorrelation function (walker-aware τ); the flattened stream
  (`has_walkers=False`) would collapse τ to ≈1 and hide the correlation. No new
  dependency.

## 6. Test strategy (pytest, `uv run pytest`)

Tests-first per task (write the failing test, implement, then green). Column in
brackets = the FR/NFR each test covers. All in `tests/test_mcmc.py`.

- `_circDiff`: `circ(0.1 − (2π−0.1)) ≈ 0.2` (wrap), `circ(3.0) == 3.0 − 2π`
  (range `[−π, π)`), `circ(π) ∈ {−π, π}`. [FR-2]
- `logPrior`: `0` for a known-admissible set (`m=1, Q=0.3, a=0.5·a_max, l=0.4`);
  `−∞` for `Q > 1`, `l > 2`, `|a| > a_max`, `a = 0`, `|a| = a_max`,
  `a_max² ≤ 0` (`m²+l²−Q² ≤ 0`), and `Δ(r_O) ≤ 0` (large `|l|`). [FR-4]
- Coupling guard: for several `arrTheta` with finite `logPrior`,
  `validateParametersBatch(stack([full(B, m), Q, a, l], 1))` does not raise.
  [FR-2/FR-4]
- `computeNoiselessAngles`: monkeypatch `shadowBoundaryBatch` to raise
  `RuntimeError("… row(s) [1, 3] …")` once then succeed; assert `bBad == [F,T,F,T]`,
  good rows filled, bad rows `NaN`, and a second call with no raise returns all
  finite. [FR-2]
- `logLikelihood` against a hand-computed value: fix a valid `(Q,a,l)`, compute
  `arrAngles = shadowBoundaryBatch(params, nR, project=False)`, build a synthetic
  `arrObs` from `θ, ψ` plus a known per-point offset, and assert
  `logLikelihood == −Σ[(Δθ)² + circ(Δψ)²]/(2σ²)` to `atol=1e-9`; assert it reads
  columns 2,3 (`θ', ψ'`), not the plane columns. [FR-1, FR-2, FR-3]
- Circular ψ residual: a `ψ` near the wrap (`ψ' = 0.01`, `ψ = 2π−0.01`) yields a
  small residual, not `≈ 2π`. [FR-2]
- `logProbability` returns `−∞` (no raise) for `a = 0`, out-of-box `Q`, and a
  monkeypatched `RuntimeError`, with shape `(B,)`. [FR-2, FR-4, FR-6]
- Vectorized walker call (no loop): monkeypatch/`inspect` to count
  `logProbability` invocations during a tiny `run_mcmc` (`vectorize=True`,
  `nW=8, nSteps=10`) and assert batched half-ensemble calls: one `(nW,3)` init
  call plus `2 × (nW/2, 3)` per step (≈ `1 + 2·nSteps` total), each returning
  `(B,)` for its batch. [FR-5, NFR-2]
- Determinism: two `runChain` calls with the same `iSeed`, config and data return
  bit-identical chains; a different seed differs. [FR-7, NFR-4]
- `autocorrTime`: an AR(1) synthetic chain (`ρ≈0.9`) gives `τ` clearly > 1; a
  too-short chain raises `AutocorrError` → returns `NaN`. [FR-8]
- `rhat`: synthetic converged chains (same target, i.i.d. draws) give `max(rhat)
  < 1.1`; chains with distinct means give `> 1.1`. [FR-9]
- `hdi`: on a sorted narrow case the interval is the narrowest `⌊0.68N⌋` window
  (known answer); on a bimodal sample the HDI is narrower than `[q16,q84]`.
  `foldedCoverage` returns the three booleans for constructed `|Q|`, `|l|`, signed
  `a` samples. [FR-11a]
- `cornerPlot`: writes a non-empty PNG to `tmp_path`; `corner` accepts the nested
  `truths` list (or the axvline fallback draws the same count of truth lines).
  [FR-10]
- End-to-end on a small synthetic dataset: `generateDataset(N=15, σ=0.1, nR=16,
  splitFrac=(0.6,0.2,0.2), seed=…)` into `tmp_path`, `loadDataset`, then
  `runBaseline(..., nW=8, nSteps=200, burnIn=50, nChains=4)` on the 3 test
  samples; assert `diagnostics.json` and three `corner_*.png` exist, the report
  has `config` + 3 `shadows` each with `tau`/`nEff`/`rhat`/`converged`/`coverage`
  booleans (computed, NOT all-pass), and the run is deterministic under the same
  seed. [FR-1, FR-12, NFR-3, NFR-4]
- Errors: `σ = 0` → `ValueError` (noiseless dataset); a dataset whose test split
  has < 3 samples → `ValueError`. [FR-12, edge case]

Not automated here: the FR-11b manual 1σ-contour visual check (a produced
artifact, explicitly excluded from the test gate per NFR-3), and any
neural-estimator comparison (Step 6).
