# Tasks 003 — Bayesian baseline

Dependency order. Tests-first where stated (write the failing test, implement,
run `uv run pytest`, then green). Each task ≈ 20–30 min. 10 tasks; no split
needed. The forward model (`shadow.py`), noise model (`noise.py`) and dataset
loader (`data_generation.py`, including its `_parseFailedRows`) are imported
as-is. `inference/mcmc.py` is the single source module this spec fills.

- [x] **T1. `_circDiff` + `logPrior` in `inference/mcmc.py` + tests.** FR-2, FR-4
  - Done when: `_circDiff(arrD)` returns `((arrD + π) mod 2π) − π` in
    `[−π, π)`; `logPrior(arrTheta (B,3), fM)` returns `0` for an admissible set
    and `−∞` for `Q∉[−1,1]`, `l∉[−2,2]`, `|a| ≥ a_max`, `a = 0`,
    `m²+l²−Q² ≤ 0`, or `Δ(r_O) ≤ 0` (using `metric.R_O_FACTOR` and
    `metric.delta`), all vectorized over `(B,3)`; `tests/test_mcmc.py` is green
    and checks the circular-difference wrap/range cases, each prior failure mode,
    and (coupling guard) that `validateParametersBatch(stack([full(B,m),Q,a,l],1))`
    does not raise for any finite-prior row.

- [x] **T2. `computeNoiselessAngles` (forward-model call + RuntimeError row isolation) + tests.** FR-2
  - Done when: `computeNoiselessAngles(arrParams (B,4), iNR)` calls
    `shadowBoundaryBatch(..., project=False)` on the working sub-batch, and on
    `RuntimeError` parses the failing indices via the imported
    `_parseFailedRows`, marks them in `bBad`, and re-runs the surviving rows
    until success, returning `(arrAngles (B,2nR−2,3), bBad (B,))` with bad rows
    `NaN`; `tests/test_mcmc.py` is green and checks a monkeypatched
    `shadowBoundaryBatch` raising `RuntimeError("… row(s) [1, 3] …")` once →
    `bBad == [F,T,F,T]`, good rows finite, bad rows `NaN`, and a clean second
    call returns all finite.

- [x] **T3. `logLikelihood` + `logProbability` + tests.** FR-1, FR-2, FR-3, FR-6, NFR-2
  - Done when: `logLikelihood(arrAngles, bBad, arrObs, fSigma)` computes
    `−Σ[(θ'−θ)² + circ(ψ'−ψ)²]/(2σ²)` vectorized over the `2·N_r−2` points
    (reading `θ'`/`ψ'` from `arrObs[:, 2]` and `arrObs[:, 3]`, no `r_p`, no
    re-clamp, `−∞` on `bBad` rows); `logProbability(arrTheta, arrObs, fM,
    fSigma, iNR)` composes `logPrior` + `computeNoiselessAngles` +
    `logLikelihood`, pre-filtering `−∞` rows and returning `(B,)` with `−∞` for
    invalid/root-failing rows without raising; `tests/test_mcmc.py` is green and
    checks a hand-computed likelihood value (`atol=1e-9`), the `ψ` wrap residual,
    `−∞` for `a=0`/out-of-box/root-failure, and that only columns 2,3 are read.

- [x] **T4. `_initWalkers` + `runChain` (emcee vectorized, deterministic) + tests.** FR-5, FR-7, NFR-2
  - Done when: `_initWalkers(fM, iNW, rng)` returns `(nW,3)` admissible starts
    by chunked rejection (uniform `Q∈[−1,1]`, `l∈[−2,2]`, `a∈[−a_max,a_max]`,
    `a=0` safety-netted, `logPrior`-finite only); `runChain(...)` builds an
    `emcee.EnsembleSampler(iNW, 3, logProbability, vectorize=True)`, reseeds
    `np.random.seed(iSeed)`, runs `run_mcmc(init, iNSteps)`, returns
    `(nSteps,nW,3)`; `tests/test_mcmc.py` is green and checks: `logProbability`
    is called in batched half-ensemble calls per step (one `(nW,3)` init, then
    `2×(nW/2,3)` per step; no per-walker loop), and two `runChain` runs with the
    same seed are bit-identical while a different seed differs.

- [x] **T5. `autocorrTime` + `rhat` + tests.** FR-8, FR-9
  - Done when: `autocorrTime(arrEnsemble (nEff,nW,3))` (walker-aware, emcee
    default) returns `max` over the 3 dimensions via
    `emcee.autocorr.integrated_time`, mapping `AutocorrError` to `NaN`;
    `rhat(arrChainMeans (nChains,nEff,3))` returns the Gelman-Rubin PSRF
    `sqrt(V/W)` per dimension (between/within-chain variances, `W > 0` guarded);
    `tests/test_mcmc.py` is green and checks an AR(1) chain gives `τ > 1`, a
    too-short chain → `NaN`, converged synthetic chains give `max(rhat) < 1.1`,
    and chains with distinct means give `> 1.1`.

- [x] **T6. `hdi` + `foldedCoverage` + tests.** FR-11a
  - Done when: `hdi(arrSamples, fCred=0.68)` returns the narrowest contiguous
    window of `⌊fCred·N⌋` sorted samples `(lo, hi)`; `foldedCoverage(Qs, Ls, As,
    QTrue, LTrue, ATrue, fCred)` returns `{"Q","l","a"}` booleans using `hdi` on
    `|Q|`, `|l|`, and signed `a`; `tests/test_mcmc.py` is green and checks a
    known narrowest-window answer, that a bimodal sample's HDI is narrower than
    `[q16,q84]`, and the three booleans on constructed folded/signed samples.

- [x] **T7. `cornerPlot` + test.** FR-10
  - Done when: `cornerPlot(arrSamples (N,3), lstTruths, sOutPath)` calls
    `corner.corner(samples, labels=["Q","a","l"], truths=[[−Q,+Q], a, [−l,+l]],
    show_titles=True, quantiles=[0.16,0.5,0.84])` and saves to `sOutPath` (with
    the `ax.axvline` fallback for extra truth lines if the installed corner
    rejects nested lists); `tests/test_mcmc.py` is green and checks a non-empty
    PNG is written to `tmp_path`.

- [x] **T8. `runMCMC` (multi-chain orchestration + walker-mean reduction) + tests.** FR-5, FR-8, FR-9
  - Done when: `runMCMC(...)` spawns `iNChains` (≥4) seeds via
    `SeedSequence(iSeed).spawn(iNChains)`, runs `runChain` per chain, reduces
    each to its per-step post-burn-in walker mean `(nEff,3)`, stacks them
    `(nChains,nEff,3)`, and returns `{samples, chainMeans, tau, nEff, rhat,
    rhatPerDim, converged}` with `converged = isfinite(tau) and max(rhat) < 1.1
    and tau < (nSteps−burnIn)/50`; `tests/test_mcmc.py` is green and checks the
    result keys, that `chainMeans.shape == (nChains, nEff, 3)`, and that the
    walker-mean reduction (not per-walker pooling) feeds `rhat`.

- [x] **T9. `runBaseline` end-to-end + tests.** FR-1, FR-12, NFR-3, NFR-4
  - Done when: `runBaseline(sDbPath, sNpyPath, lstIdx=None, iSeed=0, iNW=32,
    iNSteps=5000, iBurnIn=1000, iThin=1, iNChains=4, sOutDir=None)` loads via
    `loadDataset`, raises `ValueError` for `σ=0` and for a test split with <3
    samples (when `lstIdx` is `None`, defaulting to the first 3 test samples),
    runs `runMCMC` per shadow, computes `foldedCoverage`, writes
    `corner_{idx}.png` per shadow and `diagnostics.json`, and returns the report
    dict; `tests/test_mcmc.py` is green and checks, on a small generated dataset
    (`N=15, σ=0.1, nR=16, splitFrac=(0.6,0.2,0.2)`), a `runBaseline(nW=8,
    nSteps=200, burnIn=50, nChains=4)` run: artifacts exist, report has `config`
    + 3 `shadows` each with `tau`/`nEff`/`rhat`/`converged`/`coverage` booleans
    (computed, NOT gated on all-pass), and the run is deterministic under the
    same seed; the `σ=0` and `<3 test` errors raise.

- [x] **T10. Full verification, lint, memory.** NFR-1, NFR-2, NFR-3, NFR-4
  - Done when: `uv run pytest` passes the full suite (new `tests/test_mcmc.py`
    plus the existing 171), `ruff check .` and `ruff format --check .` are clean
    (line-length 85, double quotes), no new dependency was added (emcee/corner
    already present), `pyproject.toml` is untouched, and `MEMORY.md` is updated
    with the current state, the key decisions (angle-space likelihood with
    circular ψ residual, flat prior + `−∞` rejection, `RuntimeError` row
    isolation reused from Spec 002, vectorized emcee, walker-mean R-hat, sorted
    narrowest-interval HDI, per-chain `np.random.seed` determinism), and any
    lessons.
