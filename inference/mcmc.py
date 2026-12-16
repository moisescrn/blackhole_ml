#!/usr/bin/env python3
#
# emcee-based Bayesian-baseline

import json
import os
from collections.abc import Sequence

import corner
import emcee
import numpy as np
from matplotlib.ticker import ScalarFormatter
from numpy.typing import NDArray

from knn_shadow.data_generation import _parseFailedRows, loadDataset
from knn_shadow.metric import R_O_FACTOR, delta
from knn_shadow.shadow import shadowBoundaryBatch


def _circDiff(arrD: NDArray[np.float64]) -> NDArray[np.float64]:
    """Shortest angular separation, wrapped into [-pi, pi)."""
    return (arrD + np.pi) % (2.0 * np.pi) - np.pi


def logPrior(arrTheta: NDArray[np.float64], fM: float) -> NDArray[np.float64]:
    """Flat proper log-prior over (Q, a, l) at fixed mass: 0 inside, -inf outside."""
    Q, a, l = arrTheta[:, 0], arrTheta[:, 1], arrTheta[:, 2]  # noqa: E741
    aMaxSq = fM**2 + l**2 - Q**2  # largest admissible spin squared
    aMax = np.sqrt(np.maximum(aMaxSq, 0.0))
    bBox = (-1.0 <= Q) & (Q <= 1.0) & (-2.0 <= l) & (l <= 2.0)
    # |a| < aMax encodes both the prior bound |a| <= aMax and the singular |a| = aMax
    bSpin = (aMaxSq > 0.0) & (a != 0.0) & (np.abs(a) < aMax)
    bDeltaO = delta(R_O_FACTOR * fM, fM, Q, a, l) > 0.0
    return np.where(bBox & bSpin & bDeltaO, 0.0, -np.inf)


def computeNoiselessAngles(
    arrParams: NDArray[np.float64], iNR: int
) -> tuple[NDArray[np.float64], NDArray[np.bool_]]:
    """Noiseless sky angles for every row; forward-model-failing rows are flagged."""
    iB = arrParams.shape[0]
    arrAngles = np.full((iB, 2 * iNR - 2, 3), np.nan)
    bBad = np.zeros(iB, dtype=bool)
    work = np.arange(iB)
    # Loops only on forward-model errors: drop the failing rows and retry the rest.
    while work.size > 0:
        try:
            arrAngles[work] = shadowBoundaryBatch(
                arrParams[work], iNR, project=False
            )
            break
        except (RuntimeError, ValueError) as fErr:
            try:
                idxBad = _parseFailedRows(fErr)  # positions inside sub-batch `work`
            except RuntimeError:
                bBad[work] = True  # unparseable: no row can be trusted
                break
            bBad[work[idxBad]] = True
            work = np.delete(work, idxBad)
    return arrAngles, bBad


def logLikelihood(
    arrAngles: NDArray[np.float64],
    bBad: NDArray[np.bool_],
    arrObs: NDArray[np.float64],
    fSigma: float,
) -> NDArray[np.float64]:
    """Gaussian log-likelihood on the sky angles; constant dropped, bad rows -inf."""
    thObs, psiObs = arrObs[:, 2], arrObs[:, 3]  # stored noisy (theta', psi')
    th, psi = arrAngles[..., 0], arrAngles[..., 1]
    dTh = thObs[None, :] - th  # plain theta residual (theta is not periodic)
    dPsi = _circDiff(psiObs[None, :] - psi)  # circular psi residual
    sq = dTh**2 + dPsi**2
    arrLogLike = -sq.sum(axis=1) / (2.0 * fSigma**2)
    return np.where(bBad, -np.inf, arrLogLike)


def logProbability(
    arrTheta: NDArray[np.float64],
    arrObs: NDArray[np.float64],
    fM: float,
    fSigma: float,
    iNR: int,
) -> NDArray[np.float64]:
    """Target log-probability: logPrior + logLikelihood, -inf for rejected rows."""
    arrLogPrior = logPrior(arrTheta, fM)
    bFinite = np.isfinite(arrLogPrior)
    out = np.full(arrTheta.shape[0], -np.inf)
    if np.any(bFinite):
        arrParams = np.column_stack(
            [np.full(int(bFinite.sum()), fM), arrTheta[bFinite]]
        )  # (k,4) cols (m, Q, a, l)
        arrAngles, bBad = computeNoiselessAngles(arrParams, iNR)
        out[bFinite] = arrLogPrior[bFinite] + logLikelihood(
            arrAngles, bBad, arrObs, fSigma
        )
    return np.where(np.isfinite(out), out, -np.inf)


def _initWalkers(
    fM: float, iNW: int, rng: np.random.Generator
) -> NDArray[np.float64]:
    """Uniform-over-admissible-box walker starts, drawn by chunked rejection."""
    arrOut = np.empty((0, 3))
    while arrOut.shape[0] < iNW:
        iNeed = iNW - arrOut.shape[0]
        iCand = int(np.ceil(1.5 * iNeed)) + 32
        arrQ = rng.uniform(-1.0, 1.0, iCand)
        arrL = rng.uniform(-2.0, 2.0, iCand)
        arrAMax = np.sqrt(np.maximum(fM**2 + arrL**2 - arrQ**2, 0.0))
        arrA = rng.uniform(-arrAMax, arrAMax)  # |a| <= a_max by construction
        arrA = np.where(arrA == 0.0, arrAMax / 1000.0, arrA)  # safety net vs a = 0
        arrTheta = np.stack([arrQ, arrA, arrL], axis=1)
        bOk = np.isfinite(logPrior(arrTheta, fM))  # reject inadmissible starts
        arrOut = np.concatenate([arrOut, arrTheta[bOk][:iNeed]], axis=0)
    return arrOut


def runChain(
    arrObs: NDArray[np.float64],
    fM: float,
    fSigma: float,
    iNR: int,
    iSeed: int,
    iNW: int,
    iNSteps: int,
) -> NDArray[np.float64]:
    """One vectorized emcee ensemble, deterministic given the seed."""
    rng = np.random.default_rng(iSeed)
    arrInit = _initWalkers(fM, iNW, rng)

    def target(arrTheta: NDArray[np.float64]) -> NDArray[np.float64]:
        # Module-level lookup, so the target stays monkeypatchable in tests
        return logProbability(arrTheta, arrObs, fM, fSigma, iNR)

    # emcee snapshots the global RNG at construction; seed it first
    np.random.seed(iSeed)  # emcee proposal RNG (global), deterministic
    sampler = emcee.EnsembleSampler(iNW, 3, target, vectorize=True)
    sampler.run_mcmc(arrInit, iNSteps, progress=False)
    return sampler.get_chain()


def runMCMC(
    arrObs: NDArray[np.float64],
    fM: float,
    fSigma: float,
    iNR: int,
    iSeed: int,
    iNW: int = 32,
    iNSteps: int = 5000,
    iBurnIn: int = 1000,
    iThin: int = 1,
    iNChains: int = 4,
) -> dict:
    """Several independent chains, one walker-mean chain each, plus diagnostics."""
    if iNChains < 4:
        raise ValueError(
            f"nChains={iNChains}; R-hat needs at least 4 independent chains."
        )
    arrChildSeeds = np.random.SeedSequence(iSeed).spawn(iNChains)
    lstMeans: list[NDArray[np.float64]] = []
    arrFlat = np.empty((0, 3))
    arrEnsemble = np.empty((0, iNW, 3))
    for c in range(iNChains):
        iChildSeed = int(arrChildSeeds[c].generate_state(1)[0])
        arrChain = runChain(arrObs, fM, fSigma, iNR, iChildSeed, iNW, iNSteps)
        arrPost = arrChain[iBurnIn::iThin]  # (nEff, nW, 3)
        lstMeans.append(arrPost.mean(axis=1))  # per-step walker mean (nEff, 3)
        if c == 0:
            arrFlat = arrPost.reshape(-1, 3)  # primary chain, flat
            arrEnsemble = arrPost  # primary chain, walker-aware
    arrChainMeans = np.stack(lstMeans)  # (nChains, nEff, 3)
    fTau = autocorrTime(arrEnsemble)  # max over 3 dims; NaN if undefined
    arrRhat = rhat(arrChainMeans)  # (3,)
    fNEffSteps = (iNSteps - iBurnIn) / iThin
    fNEff = fNEffSteps / fTau if np.isfinite(fTau) else float("nan")
    bRhat = float(np.max(arrRhat)) < 1.1
    bConverged = bool(np.isfinite(fTau) and bRhat and fTau < fNEffSteps / 50.0)
    return {
        "samples": arrFlat,
        "chainMeans": arrChainMeans,
        "tau": fTau,
        "rhat": float(np.max(arrRhat)),
        "rhatPerDim": arrRhat,
        "nEff": fNEff,
        "converged": bConverged,
    }


def autocorrTime(arrEnsemble: NDArray[np.float64]) -> float:
    """Autocorrelation time of a (steps, walkers, dims) ensemble, max over dims."""
    try:
        # emcee reads a 3-D array as (steps, walkers, dims), τ averaged over walkers
        arrTau = emcee.autocorr.integrated_time(arrEnsemble)
        return float(np.max(arrTau))  # per-dim tau, the scalar criterion is the max
    except emcee.autocorr.AutocorrError:
        return float("nan")  # chain too short: convergence not established


def rhat(arrChainMeans: NDArray[np.float64]) -> NDArray[np.float64]:
    """Gelman-Rubin PSRF per dimension across independent chains."""
    iNC, iNE, _ = arrChainMeans.shape
    arrW = arrChainMeans.var(axis=1, ddof=1).mean(axis=0)  # within-chain variance
    arrMean = arrChainMeans.mean(axis=1)  # per-chain mean
    arrGrand = arrMean.mean(axis=0)  # grand mean
    arrB = (iNE / (iNC - 1.0)) * ((arrMean - arrGrand) ** 2).sum(axis=0)
    arrV = ((iNE - 1.0) / iNE) * arrW + ((iNC + 1.0) / (iNC * iNE)) * arrB
    arrOut = np.full(arrW.shape, np.inf)  # W = 0 cannot be rescaled -> not converged
    bOk = arrW > 0.0
    arrOut[bOk] = np.sqrt(arrV[bOk] / arrW[bOk])
    return arrOut


def hdi(arrSamples: NDArray[np.float64], fCred: float = 0.68) -> tuple[float, float]:
    """Narrowest contiguous window of sorted samples holding fCred of the mass."""
    arrSorted = np.sort(np.asarray(arrSamples, dtype=np.float64))
    iN = arrSorted.size
    iK = max(1, int(np.floor(fCred * iN)))  # samples per candidate window
    arrW = arrSorted[iK - 1 :] - arrSorted[: iN - iK + 1]  # window widths
    i = int(np.argmin(arrW))
    return float(arrSorted[i]), float(arrSorted[i + iK - 1])


def foldedCoverage(
    arrSamplesQ: NDArray[np.float64],
    arrSamplesL: NDArray[np.float64],
    arrSamplesA: NDArray[np.float64],
    fQTrue: float,
    fLTrue: float,
    fATrue: float,
    fCred: float = 0.68,
) -> dict[str, bool]:
    """Per-parameter truth coverage: |Q| and |l| folded, a signed."""
    fQLo, fQHi = hdi(np.abs(arrSamplesQ), fCred)
    fLLo, fLHi = hdi(np.abs(arrSamplesL), fCred)
    fALo, fAHi = hdi(arrSamplesA, fCred)
    return {
        "Q": bool(fQLo <= abs(fQTrue) <= fQHi),
        "l": bool(fLLo <= abs(fLTrue) <= fLHi),
        "a": bool(fALo <= fATrue <= fAHi),
    }


def cornerPlot(
    arrSamples: NDArray[np.float64],
    arrTrue: Sequence[float],
    sOutPath: str,
) -> None:
    """Corner plot of (Q, a, l) with a top title carrying true (m, Q, a, l)."""
    fM, fQTrue, fATrue, fLTrue = (float(v) for v in arrTrue)
    #lstTruths = [[-fQTrue, fQTrue], fATrue, [-fLTrue, fLTrue]]
    lstTruths = [abs(fQTrue), fATrue, abs(fLTrue)]
    lstLabels = ["Q", "a", "l"]
    iNDim = arrSamples.shape[1]
    fig = corner.corner(
        arrSamples,
        labels=lstLabels,
        truths=lstTruths,
        quantiles=[0.16, 0.5, 0.84],
        color="tab:blue",
    )
    # Nested truths (both sign modes of Q and l) are rejected by corner
    # Show true values in the plots
    arrAxes = np.array(fig.axes).reshape(iNDim, iNDim)
    for i in range(iNDim):
        for j in range(iNDim):
            ax = arrAxes[i, j]
            if i == j:
                for fTruth in np.atleast_1d(lstTruths[i]):  # scalars: one line
                    ax.axvline(
                        float(fTruth),
                        color="tab:red",
                        linestyle="--",
                        linewidth=1.0,
                    )
            elif i > j:  # 2-D panel: y = parameter i, x = parameter j
                for fTruth in np.atleast_1d(lstTruths[j]):
                    ax.axvline(
                        float(fTruth),
                        color="tab:red",
                        linestyle="--",
                        linewidth=1.0,
                    )
                for fTruth in np.atleast_1d(lstTruths[i]):
                    ax.axhline(
                        float(fTruth),
                        color="tab:red",
                        linestyle="--",
                        linewidth=1.0,
                    )
    # Add title
    fig.suptitle(
        f"TRUE (m, |Q|, a, |l|) = ({fM:.3g}, {lstTruths[0]:.3g}, {lstTruths[1]:.3g}, {lstTruths[2]:.3g})",
        fontsize=12,
    )
    fig.savefig(sOutPath)


def runBaseline(
    sDbPath: str,
    sNpyPath: str,
    lstIdx: Sequence[int] | None = None,
    iSeed: int = 0,
    iNW: int = 32,
    iNSteps: int = 5000,
    iBurnIn: int = 1000,
    iThin: int = 1,
    iNChains: int = 4,
    sOutDir: str | None = None,
) -> dict:
    """End-to-end consistency check on a handful of test-split shadows."""
    arrParams, arrBoundary, arrSplit, cfg = loadDataset(sDbPath, sNpyPath)
    fSigma = float(cfg["sigma"])
    iNR = int(cfg["N_r"])
    if fSigma == 0.0:
        raise ValueError(
            "σ must be > 0 for the Bayesian baseline (noiseless shadow is "
            "degenerate)."
        )
    arrTestIdx = np.where(arrSplit == 2)[0]
    if lstIdx is None:
        if arrTestIdx.size < 3:
            raise ValueError(
                f"test split has {arrTestIdx.size} samples; need at least 3."
            )
        lstIdx = arrTestIdx[:3].tolist()
    sOutDir = sOutDir or os.path.join(os.path.dirname(sDbPath), "baseline")
    os.makedirs(sOutDir, exist_ok=True)

    lstReports: list[dict] = []
    for iIdx in lstIdx:
        fM, fQ, fA, fL = (float(v) for v in arrParams[iIdx])  # noqa: E741
        arrObs = arrBoundary[iIdx]  # (2·N_r−2, 5) noisy boundary
        res = runMCMC(
            arrObs, fM, fSigma, iNR, iSeed, iNW, iNSteps, iBurnIn, iThin, iNChains
        )
        arrQ, arrA, arrL = res["samples"].T  # (Q, a, l) columns
        dictCov = foldedCoverage(arrQ, arrL, arrA, fQ, fL, fA)
        cornerPlot(
            res["samples"],
            (fM, fQ, fA, fL),
            os.path.join(sOutDir, f"corner_{iIdx}.png"),
        )
        lstReports.append(
            {
                "index": int(iIdx),
                "true": {"m": fM, "Q": fQ, "a": fA, "l": fL},
                "tau": res["tau"],
                "nEff": res["nEff"],
                "rhat": res["rhat"],
                "converged": res["converged"],
                "coverage": dictCov,
                "hdi": {
                    "Q": list(hdi(np.abs(arrQ))),
                    "l": list(hdi(np.abs(arrL))),
                    "a": list(hdi(arrA)),
                },
            }
        )

    dictReport = {
        "config": {
            "seed": iSeed,
            "nW": iNW,
            "nSteps": iNSteps,
            "burnIn": iBurnIn,
            "thin": iThin,
            "nChains": iNChains,
            "sigma": fSigma,
            "N_r": iNR,
            "shadows": list(lstIdx),
        },
        "shadows": lstReports,
    }
    sJson = os.path.join(sOutDir, "diagnostics.json")
    with open(sJson, "w") as objFile:
        # tau / nEff may be NaN for an unconverged run: keep them, don't fail
        json.dump(dictReport, objFile, indent=2, allow_nan=True)
    return dictReport
