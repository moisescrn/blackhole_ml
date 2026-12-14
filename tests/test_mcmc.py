import json
import sys
from pathlib import Path

import emcee
import numpy as np
import pytest
from numpy.typing import NDArray

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import inference.mcmc as mcmc  # noqa: E402
from inference.mcmc import (  # noqa: E402
    _circDiff,
    _initWalkers,
    autocorrTime,
    computeNoiselessAngles,
    cornerPlot,
    foldedCoverage,
    hdi,
    logLikelihood,
    logPrior,
    logProbability,
    rhat,
    runBaseline,
    runChain,
    runMCMC,
)
from knn_shadow.data_generation import (  # noqa: E402
    generateDataset,
    loadDataset,
)
from knn_shadow.metric import validateParametersBatch  # noqa: E402
from knn_shadow.shadow import shadowBoundaryBatch  # noqa: E402

TWO_PI: float = 2.0 * np.pi


def aMaxOf(fM: float, fQ: float, fL: float) -> float:
    """Largest admissible spin sqrt(m^2 + l^2 - Q^2) for one triple."""
    return float(np.sqrt(max(fM**2 + fL**2 - fQ**2, 0.0)))


def testCircDiffWrapsAcrossTheCut() -> None:
    arrRes = _circDiff(np.array([0.1 - (TWO_PI - 0.1)]))
    assert arrRes.tolist() == pytest.approx([0.2])


@pytest.mark.parametrize(
    ("fIn", "fExpected"),
    [
        (4.0, 4.0 - TWO_PI),  # just above pi wraps to negative
        (-4.0, -4.0 + TWO_PI),
        (3.0, 3.0),  # already inside [-pi, pi)
        (-3.0, -3.0),
        (0.5, 0.5),
        (0.0, 0.0),
    ],
)
def testCircDiffLiesInMinusPiPi(fIn: float, fExpected: float) -> None:
    fRes = float(_circDiff(np.array([fIn]))[0])
    assert fRes == pytest.approx(fExpected)
    assert -np.pi <= fRes < np.pi


def testCircDiffOfPiIsAtTheCut() -> None:
    fRes = float(_circDiff(np.array([np.pi]))[0])
    assert abs(fRes) == pytest.approx(np.pi)
    assert -np.pi <= fRes < np.pi


def testCircDiffIsVectorized() -> None:
    arrD = np.array([[0.1, 0.2], [TWO_PI + 0.3, -4.0]])
    arrRes = _circDiff(arrD)
    assert arrRes.shape == arrD.shape
    assert arrRes.ravel().tolist() == pytest.approx([0.1, 0.2, 0.3, -4.0 + TWO_PI])


def testLogPriorIsZeroInsideTheAdmissibleRegion() -> None:
    fM, fQ, fL = 1.0, 0.3, 0.4
    arrTheta = np.array([[fQ, 0.5 * aMaxOf(fM, fQ, fL), fL]])
    assert float(logPrior(arrTheta, fM)[0]) == 0.0


def testLogPriorRejectsParametersOutsideTheBox() -> None:
    fM = 1.0
    arrTheta = np.array(
        [
            [1.5, 0.5 * aMaxOf(fM, 1.5, 1.9), 1.9],  # Q > 1
            [-1.5, 0.5 * aMaxOf(fM, -1.5, 1.9), 1.9],  # Q < -1
            [0.0, 0.5 * aMaxOf(fM, 0.0, 2.5), 2.5],  # l > 2
            [0.0, 0.5 * aMaxOf(fM, 0.0, -2.5), -2.5],  # l < -2
        ]
    )
    assert np.all(np.isneginf(logPrior(arrTheta, fM)))


def testLogPriorRejectsSingularAndOutOfRangeSpin() -> None:
    fM, fQ, fL = 1.0, 0.3, 0.4
    fAMax = aMaxOf(fM, fQ, fL)
    arrTheta = np.array(
        [
            [fQ, 0.0, fL],  # a = 0
            [fQ, fAMax, fL],  # |a| = a_max
            [fQ, -fAMax, fL],
            [fQ, 1.05 * fAMax, fL],  # |a| > a_max
            [fQ, -1.05 * fAMax, fL],
        ]
    )
    assert np.all(np.isneginf(logPrior(arrTheta, fM)))


def testLogPriorRejectsNonPositiveMaxSpin() -> None:
    # Q and l inside the box, but m^2 + l^2 - Q^2 <= 0
    arrTheta = np.array([[1.0, 0.1, 0.0]])
    assert np.all(np.isneginf(logPrior(arrTheta, 0.5)))


def testLogPriorRejectsNegativeDeltaAtObserver() -> None:
    # Isolated: box and spin valid at m = 0.1, only delta(r_O) <= 0 fails
    arrTheta = np.array([[0.0, 0.5 * aMaxOf(0.1, 0.0, 1.9), 1.9]])
    assert np.all(np.isneginf(logPrior(arrTheta, 0.1)))
    assert np.isneginf(logPrior(np.array([[0.0, 0.001, 5.0]]), 1.0))[0]


def testLogPriorIsVectorizedOverRows() -> None:
    fM = 1.0
    arrTheta = np.array(
        [
            [0.3, 0.5 * aMaxOf(fM, 0.3, 0.4), 0.4],
            [-0.5, -0.3, 0.7],
            [0.0, 0.0, 0.0],  # a = 0
            [2.0, 0.1, 0.1],  # Q out of the box
        ]
    )
    arrRes = logPrior(arrTheta, fM)
    assert arrRes.shape == (4,)
    assert np.isfinite(arrRes).tolist() == [True, True, False, False]
    assert np.all(arrRes[np.isfinite(arrRes)] == 0.0)


def testFinitePriorImpliesValidParameters() -> None:
    fM = 1.0
    arrTheta = np.array(
        [
            [0.3, 0.5 * aMaxOf(fM, 0.3, 0.4), 0.4],
            [-0.5, -0.3, 0.7],
            [0.9, 0.1, -1.5],
            [0.0, 0.95, 0.0],
            [-0.2, -1.0, 1.2],
        ]
    )
    assert bool(np.all(np.isfinite(logPrior(arrTheta, fM))))
    arrParams = np.column_stack([np.full(arrTheta.shape[0], fM), arrTheta])
    validateParametersBatch(arrParams)  # finite prior must imply a valid set


def _admissibleParams(fM: float = 1.0) -> NDArray[np.float64]:
    """Four admissible (m, Q, a, l) rows the forward model can evaluate."""
    arrTheta = np.array(
        [
            [0.3, 0.2, 0.4],
            [-0.4, -0.3, 0.5],
            [0.1, 0.15, -0.6],
            [0.0, 0.6, 1.0],
        ]
    )
    return np.column_stack([np.full(arrTheta.shape[0], fM), arrTheta])


def testComputeNoiselessAnglesIsolatesFailingRows(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    arrParams = _admissibleParams()
    iNR = 16
    lstRows: list[int] = []

    def fakeBatch(
        arrSub: NDArray[np.float64], iNR: int = 128, project: bool = True
    ) -> NDArray[np.float64]:
        lstRows.append(arrSub.shape[0])
        if len(lstRows) == 1:
            raise RuntimeError(
                "Photon-orbit batch root solve failed for row(s) [1, 3]."
            )
        return shadowBoundaryBatch(arrSub, iNR, project=project)

    monkeypatch.setattr(mcmc, "shadowBoundaryBatch", fakeBatch)
    arrAngles, bBad = computeNoiselessAngles(arrParams, iNR)

    assert lstRows == [4, 2]  # full batch first, then only the survivors
    assert bBad.shape == (4,)
    assert bBad.tolist() == [False, True, False, True]
    assert arrAngles.shape == (4, 2 * iNR - 2, 3)
    assert np.all(np.isfinite(arrAngles[[0, 2]]))
    assert np.all(np.isnan(arrAngles[[1, 3]]))
    arrRef = shadowBoundaryBatch(arrParams[[0, 2]], iNR, project=False)
    assert np.allclose(arrAngles[[0, 2]], arrRef)


def testComputeNoiselessAnglesIsolatesValueErrorRows(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    arrParams = _admissibleParams()
    iNR = 16
    lstRows: list[int] = []

    def fakeBatch(
        arrSub: NDArray[np.float64], iNR: int = 128, project: bool = True
    ) -> NDArray[np.float64]:
        lstRows.append(arrSub.shape[0])
        if len(lstRows) == 1:
            raise ValueError("Invalid parameter set in row(s) [1]: a = 0.")
        return shadowBoundaryBatch(arrSub, iNR, project=project)

    monkeypatch.setattr(mcmc, "shadowBoundaryBatch", fakeBatch)
    arrAngles, bBad = computeNoiselessAngles(arrParams, iNR)

    assert lstRows == [4, 3]
    assert bBad.tolist() == [False, True, False, False]
    assert np.all(np.isfinite(arrAngles[[0, 2, 3]]))
    assert np.all(np.isnan(arrAngles[1]))


def testComputeNoiselessAnglesMarksAllRowsBadOnAnUnparseableError(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    arrParams = _admissibleParams()

    def fakeBatch(
        arrSub: NDArray[np.float64], iNR: int = 128, project: bool = True
    ) -> NDArray[np.float64]:
        raise RuntimeError("root solve failed without a row list")

    monkeypatch.setattr(mcmc, "shadowBoundaryBatch", fakeBatch)
    arrAngles, bBad = computeNoiselessAngles(arrParams, 16)

    assert np.all(bBad)
    assert np.all(np.isnan(arrAngles))


def testComputeNoiselessAnglesReturnsFiniteAnglesWhenNoRowFails() -> None:
    arrParams = _admissibleParams()
    iNR = 16
    arrAngles, bBad = computeNoiselessAngles(arrParams, iNR)

    assert bBad.shape == (4,)
    assert not np.any(bBad)
    assert arrAngles.shape == (4, 2 * iNR - 2, 3)
    assert np.all(np.isfinite(arrAngles))
    assert np.allclose(arrAngles, shadowBoundaryBatch(arrParams, iNR, project=False))


def _obsFromAngles(arrRow: NDArray[np.float64]) -> NDArray[np.float64]:
    """Wrap one noiseless angle row (theta, psi, r_p) as a (P,5) observation."""
    arrObs = np.zeros((arrRow.shape[0], 5))
    arrObs[:, 2] = arrRow[:, 0]
    arrObs[:, 3] = arrRow[:, 1]
    arrObs[:, 4] = arrRow[:, 2]
    return arrObs


def testLogLikelihoodMatchesHandComputedValue() -> None:
    fM, fSigma, iNR = 1.0, 0.1, 16
    arrParams = _admissibleParams(fM)[[0]]
    arrAngles = shadowBoundaryBatch(arrParams, iNR, project=False)
    iP = arrAngles.shape[1]
    arrDTh = np.linspace(-0.02, 0.02, iP)
    arrDPsi = np.linspace(-0.05, 0.05, iP)
    arrObs = _obsFromAngles(arrAngles[0])
    arrObs[:, 2] += arrDTh
    arrObs[:, 3] += arrDPsi

    arrRes = logLikelihood(arrAngles, np.zeros(1, dtype=bool), arrObs, fSigma)

    fExpected = -np.sum(arrDTh**2 + _circDiff(arrDPsi) ** 2) / (2.0 * fSigma**2)
    assert arrRes.shape == (1,)
    assert float(arrRes[0]) == pytest.approx(fExpected, abs=1e-9)


def testLogLikelihoodReturnsMinusInfForBadRows() -> None:
    arrAngles = np.zeros((2, 4, 3))
    arrObs = np.zeros((4, 5))
    arrRes = logLikelihood(arrAngles, np.array([False, True]), arrObs, 0.1)
    assert arrRes.shape == (2,)
    assert np.isfinite(arrRes[0])
    assert np.isneginf(arrRes[1])


def testLogLikelihoodUsesCircularPsiResidual() -> None:
    fSigma = 0.1
    arrAngles = np.array([[[0.0, TWO_PI - 0.01, 0.0]]])  # psi near the wrap
    arrObs = np.zeros((1, 5))
    arrObs[0, 2] = 0.0
    arrObs[0, 3] = 0.01

    arrRes = logLikelihood(arrAngles, np.zeros(1, dtype=bool), arrObs, fSigma)

    fExpected = -(0.02**2) / (2.0 * fSigma**2)  # circular gap, not ~2*pi
    assert float(arrRes[0]) == pytest.approx(fExpected, abs=1e-9)
    assert float(arrRes[0]) > -1.0


def testLogLikelihoodReadsOnlyTheAngleColumns() -> None:
    fM, fSigma, iNR = 1.0, 0.1, 16
    arrParams = _admissibleParams(fM)[[1]]
    arrAngles = shadowBoundaryBatch(arrParams, iNR, project=False)
    bBad = np.zeros(1, dtype=bool)
    arrObs = _obsFromAngles(arrAngles[0])
    fBase = float(logLikelihood(arrAngles, bBad, arrObs, fSigma)[0])

    arrPlane = arrObs.copy()
    arrPlane[:, 0] += 5.0
    arrPlane[:, 1] -= 3.0
    fPlane = float(logLikelihood(arrAngles, bBad, arrPlane, fSigma)[0])
    assert fPlane == pytest.approx(fBase, abs=1e-12)

    arrTh = arrObs.copy()
    arrTh[:, 2] += 0.03
    fTh = float(logLikelihood(arrAngles, bBad, arrTh, fSigma)[0])
    assert fTh != pytest.approx(fBase, abs=1e-6)

    arrPsi = arrObs.copy()
    arrPsi[:, 3] += 0.03
    fPsi = float(logLikelihood(arrAngles, bBad, arrPsi, fSigma)[0])
    assert fPsi != pytest.approx(fBase, abs=1e-6)


def testLogProbabilityReturnsMinusInfForInvalidRowsWithoutRaising(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fM, fSigma, iNR = 1.0, 0.1, 16
    arrObs = _obsFromAngles(
        shadowBoundaryBatch(_admissibleParams(fM)[[0]], iNR, project=False)[0]
    )
    arrTheta = np.array(
        [
            [0.3, 0.0, 0.4],  # a = 0
            [2.0, 0.1, 0.1],  # Q out of the box
        ]
    )
    arrRes = logProbability(arrTheta, arrObs, fM, fSigma, iNR)
    assert arrRes.shape == (2,)
    assert np.all(np.isneginf(arrRes))


def testLogProbabilityMapsRootFailuresToMinusInf(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fM, fSigma, iNR = 1.0, 0.1, 16
    arrObs = _obsFromAngles(
        shadowBoundaryBatch(_admissibleParams(fM)[[0]], iNR, project=False)[0]
    )

    def fakeBatch(
        arrSub: NDArray[np.float64], iNR: int = 128, project: bool = True
    ) -> NDArray[np.float64]:
        iB = arrSub.shape[0]
        raise RuntimeError(
            f"Photon-orbit batch root solve failed for row(s) "
            f"[{', '.join(str(i) for i in range(iB))}]."
        )

    monkeypatch.setattr(mcmc, "shadowBoundaryBatch", fakeBatch)
    arrTheta = np.array([[0.3, 0.2, 0.4], [-0.4, -0.3, 0.5]])
    arrRes = logProbability(arrTheta, arrObs, fM, fSigma, iNR)
    assert arrRes.shape == (2,)
    assert np.all(np.isneginf(arrRes))


def testLogProbabilityCoercesNonFiniteLikelihoodToMinusInf(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fM, fSigma, iNR = 1.0, 0.1, 16
    arrObs = _obsFromAngles(
        shadowBoundaryBatch(_admissibleParams(fM)[[0]], iNR, project=False)[0]
    )

    def fakeLikelihood(
        arrAngles: NDArray[np.float64],
        bBad: NDArray[np.bool_],
        arrObsArg: NDArray[np.float64],
        fSigmaArg: float,
    ) -> NDArray[np.float64]:
        return np.array([0.0, np.nan, np.inf])  # one NaN, one +inf

    monkeypatch.setattr(mcmc, "logLikelihood", fakeLikelihood)
    arrTheta = np.array([[0.3, 0.2, 0.4], [-0.4, -0.3, 0.5], [0.1, 0.15, -0.6]])
    arrRes = logProbability(arrTheta, arrObs, fM, fSigma, iNR)

    assert np.isfinite(arrRes[0])
    assert np.isneginf(arrRes[1])
    assert np.isneginf(arrRes[2])


def testLogProbabilityComposesPriorAndLikelihood() -> None:
    fM, fSigma, iNR = 1.0, 0.1, 16
    arrParams = _admissibleParams(fM)
    arrObs = _obsFromAngles(
        shadowBoundaryBatch(arrParams[[0]], iNR, project=False)[0]
    )
    arrTheta = arrParams[:, 1:]

    arrRes = logProbability(arrTheta, arrObs, fM, fSigma, iNR)

    arrAngles, bBad = computeNoiselessAngles(arrParams, iNR)
    arrExpected = logPrior(arrTheta, fM) + logLikelihood(
        arrAngles, bBad, arrObs, fSigma
    )
    assert arrRes.shape == (4,)
    assert np.all(np.isfinite(arrRes))
    assert np.allclose(arrRes, arrExpected)


def testInitWalkersReturnsAdmissibleStarts() -> None:
    fM, iNW = 1.0, 16
    arrInit = _initWalkers(fM, iNW, np.random.default_rng(3))

    assert arrInit.shape == (iNW, 3)
    assert np.all(np.isfinite(logPrior(arrInit, fM)))

    Q, a, l = arrInit[:, 0], arrInit[:, 1], arrInit[:, 2]  # noqa: E741
    assert np.all((-1.0 <= Q) & (Q <= 1.0))
    assert np.all((-2.0 <= l) & (l <= 2.0))
    arrAMax = np.sqrt(np.maximum(fM**2 + l**2 - Q**2, 0.0))
    assert np.all(np.abs(a) < arrAMax)
    assert np.all(a != 0.0)


def testInitWalkersIsDeterministicUnderTheSameSeed() -> None:
    arrA = _initWalkers(1.0, 12, np.random.default_rng(7))
    arrB = _initWalkers(1.0, 12, np.random.default_rng(7))
    arrC = _initWalkers(1.0, 12, np.random.default_rng(8))

    assert np.array_equal(arrA, arrB)
    assert not np.array_equal(arrA, arrC)


def testRunChainCallsLogProbabilityInBatchesPerStep(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fM, fSigma, iNR, iNW, iNSteps = 1.0, 0.1, 16, 8, 10
    arrObs = _obsFromAngles(
        shadowBoundaryBatch(_admissibleParams(fM)[[0]], iNR, project=False)[0]
    )
    lstInShapes: list[tuple[int, ...]] = []
    lstOutShapes: list[tuple[int, ...]] = []

    def countingTarget(
        arrTheta: NDArray[np.float64],
        arrObsArg: NDArray[np.float64],
        fMArg: float,
        fSigmaArg: float,
        iNRArg: int,
    ) -> NDArray[np.float64]:
        lstInShapes.append(arrTheta.shape)
        arrOut = logProbability(arrTheta, arrObsArg, fMArg, fSigmaArg, iNRArg)
        lstOutShapes.append(arrOut.shape)
        return arrOut

    monkeypatch.setattr(mcmc, "logProbability", countingTarget)
    arrChain = runChain(arrObs, fM, fSigma, iNR, 11, iNW, iNSteps)

    assert arrChain.shape == (iNSteps, iNW, 3)
    # One batched initial-state call, then one batched call per red/blue half
    arrIn = np.array(lstInShapes)
    assert arrIn.shape[0] == 2 * iNSteps + 1
    assert (arrIn == (iNW, 3)).all(axis=1).sum() == 1
    assert (arrIn == (iNW // 2, 3)).all(axis=1).sum() == 2 * iNSteps
    arrRows = arrIn[:, 0]
    assert arrIn.shape[1] == 2  # 2-D batches, never a per-walker call of shape (3,)
    assert np.all(arrRows > 1)
    assert lstOutShapes == [(int(iRows),) for iRows in arrRows]


def testRunChainIsDeterministicUnderTheSameSeed() -> None:
    fM, fSigma, iNR, iNW, iNSteps = 1.0, 0.1, 16, 8, 12
    arrObs = _obsFromAngles(
        shadowBoundaryBatch(_admissibleParams(fM)[[0]], iNR, project=False)[0]
    )

    arrA = runChain(arrObs, fM, fSigma, iNR, 5, iNW, iNSteps)
    arrB = runChain(arrObs, fM, fSigma, iNR, 5, iNW, iNSteps)
    arrC = runChain(arrObs, fM, fSigma, iNR, 6, iNW, iNSteps)

    assert arrA.shape == (iNSteps, iNW, 3)
    assert np.array_equal(arrA, arrB)
    assert not np.array_equal(arrA, arrC)


def _ar1Chain(
    iNSteps: int, fRho: float, iSeed: int, iNW: int = 8
) -> NDArray[np.float64]:
    """Synthetic 3-D AR(1) ensemble (steps, walkers, dims): x[t]=rho*x[t-1]+eps."""
    rng = np.random.default_rng(iSeed)
    arrX = np.zeros((iNSteps, iNW, 3))
    for t in range(1, iNSteps):
        arrX[t] = fRho * arrX[t - 1] + rng.normal(0.0, 1.0, (iNW, 3))
    return arrX


def testAutocorrTimeIsAboveOneForACorrelatedChain() -> None:
    arrEnsemble = _ar1Chain(4000, 0.9, 0, iNW=8)

    fTau = autocorrTime(arrEnsemble)

    assert np.isfinite(fTau)
    assert fTau > 1.0


def testAutocorrTimeTakesTheMaxOverTheThreeDimensions() -> None:
    arrEnsemble = _ar1Chain(4000, 0.9, 0, iNW=8)
    arrPerDim = emcee.autocorr.integrated_time(arrEnsemble)

    fTau = autocorrTime(arrEnsemble)

    assert arrPerDim.shape == (3,)
    assert fTau == pytest.approx(float(np.max(arrPerDim)))


def testAutocorrTimeIsWalkerAwareNotFlattened() -> None:
    # Flattening interleaves independent walkers and hides the lag correlation
    arrEnsemble = _ar1Chain(4000, 0.9, 0, iNW=8)
    arrFlat = arrEnsemble.reshape(-1, 3)
    fFlat = float(np.max(emcee.autocorr.integrated_time(arrFlat, has_walkers=False)))

    fTau = autocorrTime(arrEnsemble)

    assert fFlat < 2.0  # the flattened stream looks almost white
    assert fTau > 5.0 * fFlat  # the walker-aware estimate recovers the correlation


def testAutocorrTimeReturnsNaNForATooShortChain() -> None:
    arrEnsemble = _ar1Chain(5, 0.9, 0, iNW=8)

    fTau = autocorrTime(arrEnsemble)

    assert np.isnan(fTau)


def testRhatIsNearOneForConvergedChains() -> None:
    rng = np.random.default_rng(1)
    arrChainMeans = rng.normal(0.0, 1.0, (4, 500, 3))  # i.i.d. draws, same target

    arrRhat = rhat(arrChainMeans)

    assert arrRhat.shape == (3,)
    assert np.all(np.isfinite(arrRhat))
    assert float(np.max(arrRhat)) < 1.1


def testRhatExceedsOnePointOneForChainsWithDistinctMeans() -> None:
    rng = np.random.default_rng(1)
    arrChainMeans = rng.normal(0.0, 1.0, (4, 500, 3))
    arrOffset = np.array([0.0, 1.0, 2.0, 3.0])[:, None, None]  # drifted chains

    arrRhat = rhat(arrChainMeans + arrOffset)

    assert float(np.max(arrRhat)) > 1.1


def testRhatReturnsInfForZeroWithinChainVariance() -> None:
    arrChainMeans = np.ones((4, 10, 3))  # each chain constant -> W = 0

    arrRhat = rhat(arrChainMeans)

    assert arrRhat.shape == (3,)
    assert np.all(np.isinf(arrRhat))


def testHdiReturnsTheNarrowestWindowHoldingTheMass() -> None:
    arrSamples = np.array([0.0, 1.0, 2.0, 3.0, 100.0])

    fLo, fHi = hdi(arrSamples, 0.6)  # k = 3; narrowest 3-window is [0, 1, 2]

    assert (fLo, fHi) == pytest.approx((0.0, 2.0))


def testHdiIsNarrowerThanTheCentralPercentileIntervalOnABimodalSample() -> None:
    # Two tight lobes (70% near 0, 30% near 10): the central interval bridges the gap
    arrSamples = np.concatenate(
        [np.linspace(-0.05, 0.05, 70), np.linspace(9.95, 10.05, 30)]
    )

    fLo, fHi = hdi(arrSamples, 0.68)

    fQLo, fQHi = np.quantile(arrSamples, [0.16, 0.84])
    assert fHi - fLo < fQHi - fQLo
    assert fLo >= -0.05 and fHi <= 0.05 + 1e-12  # stays inside the dominant lobe


def testFoldedCoverageFoldsQAndLButKeepsASigned() -> None:
    arrTight = np.linspace(-0.02, 0.02, 100)
    arrQ = np.concatenate([3.0 + arrTight, -3.0 + arrTight])  # |Q| ~ 3
    arrL = np.concatenate([1.0 + arrTight, -1.0 + arrTight])  # |l| ~ 1
    arrA = 0.5 + arrTight  # a is not degenerate, kept signed

    assert foldedCoverage(arrQ, arrL, arrA, 3.0, 1.0, 0.5) == {
        "Q": True,
        "l": True,
        "a": True,
    }

    covOut = foldedCoverage(arrQ, arrL, arrA, 3.0, 2.0, -0.5)
    assert covOut["Q"] is True
    assert covOut["l"] is False  # |l| truth outside the folded HDI around 1
    assert covOut["a"] is False  # signed a: the negative mirror is not covered


def _isTruthLine(objLine: object) -> bool:
    """True for the thin black dashed truth overlays (corner draws lw 1.5)."""
    return bool(
        objLine.get_linewidth() == pytest.approx(1.0)
        and objLine.get_linestyle() == "--"
        and objLine.get_color() == "k"
    )


def testCornerPlotWritesANonEmptyPngWithTruthLines(tmp_path: Path) -> None:
    import matplotlib.pyplot as plt

    rng = np.random.default_rng(0)
    arrSamples = rng.normal(size=(200, 3)) * np.array([0.4, 0.05, 0.3])
    arrSamples[:, 1] += 0.3
    lstTruths = [[-0.5, 0.5], 0.3, [-0.2, 0.2]]
    sOutPath = str(tmp_path / "corner.png")

    cornerPlot(arrSamples, lstTruths, sOutPath)
    fig = plt.gcf()

    try:
        assert Path(sOutPath).is_file()
        assert Path(sOutPath).stat().st_size > 0

        arrAxes = np.array(fig.axes).reshape(arrSamples.shape[1], -1)
        lstDiag = [
            sum(_isTruthLine(objLine) for objLine in arrAxes[i, i].lines)
            for i in range(arrSamples.shape[1])
        ]
        # both ±Q, the signed a, both ±l on the diagonal
        assert lstDiag == [2, 1, 2]

        # lower-triangle 2-D panels: column truth is vertical, row truth horizontal
        for i in range(arrSamples.shape[1]):
            for j in range(i):
                lstOnPanel = [
                    objLine
                    for objLine in arrAxes[i, j].lines
                    if _isTruthLine(objLine)
                ]
                nVertical = sum(
                    objLine.get_xdata()[0] == objLine.get_xdata()[1]
                    for objLine in lstOnPanel
                )
                nHorizontal = sum(
                    objLine.get_ydata()[0] == objLine.get_ydata()[1]
                    for objLine in lstOnPanel
                )
                assert nVertical == len(np.atleast_1d(lstTruths[j]))
                assert nHorizontal == len(np.atleast_1d(lstTruths[i]))
    finally:
        plt.close(fig)


def _tinyRun(iSeed: int = 21, iNR: int = 16) -> dict:
    """Short 4-chain run on one admissible shadow, for orchestration tests."""
    arrObs = _obsFromAngles(
        shadowBoundaryBatch(_admissibleParams(1.0)[[0]], iNR, project=False)[0]
    )
    return runMCMC(
        arrObs, 1.0, 0.1, iNR, iSeed, iNW=8, iNSteps=60, iBurnIn=10, iNChains=4
    )


def testRunMCMCReturnsTheDiagnosticsDict() -> None:
    res = _tinyRun()

    assert set(res) == {
        "samples",
        "chainMeans",
        "tau",
        "rhat",
        "rhatPerDim",
        "nEff",
        "converged",
    }
    assert isinstance(res["converged"], bool)
    assert np.ndim(res["rhat"]) == 0  # scalar max over the dimensions


def testRunMCMCStacksWalkerMeanChainsAndKeepsThePrimaryFlatSamples() -> None:
    res = _tinyRun()

    assert res["chainMeans"].shape == (4, 50, 3)  # nChains x nEff x nDim
    assert res["samples"].shape == (50 * 8, 3)  # primary chain, post-burn-in flat
    assert res["rhatPerDim"].shape == (3,)


def testRunMCMCFeedsTheWalkerMeanChainsToRhat(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    lstShapes: list[tuple[int, ...]] = []

    def recordingRhat(arrChainMeans: NDArray[np.float64]) -> NDArray[np.float64]:
        lstShapes.append(arrChainMeans.shape)
        return np.ones(3)

    monkeypatch.setattr(mcmc, "rhat", recordingRhat)
    res = _tinyRun()

    assert lstShapes == [(4, 50, 3)]  # stacked per-step walker means, not per-walker
    assert np.all(res["rhatPerDim"] == 1.0)


def testRunMCMCFeedsThePostBurnInEnsembleToAutocorrTime(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    lstShapes: list[tuple[int, ...]] = []

    def recordingAutocorr(arrEnsemble: NDArray[np.float64]) -> float:
        lstShapes.append(arrEnsemble.shape)
        return 2.0

    monkeypatch.setattr(mcmc, "autocorrTime", recordingAutocorr)
    res = _tinyRun()

    # primary chain post-burn-in ensemble (steps, walkers, dims), not flattened
    assert lstShapes == [(50, 8, 3)]
    assert res["tau"] == pytest.approx(2.0)
    assert res["nEff"] == pytest.approx(50 / 2.0)


def testRunMCMCRejectsFewerThanFourChains() -> None:
    # R-hat needs at least 4 independent chains
    arrObs = _obsFromAngles(
        shadowBoundaryBatch(_admissibleParams(1.0)[[0]], 16, project=False)[0]
    )

    with pytest.raises(ValueError, match="at least 4"):
        runMCMC(arrObs, 1.0, 0.1, 16, 21, iNW=8, iNSteps=20, iBurnIn=5, iNChains=3)


def _smallDataset(
    sDir: Path,
    iN: int = 15,
    fSigma: float = 0.1,
    splitFrac: tuple[float, float, float] = (0.6, 0.2, 0.2),
    iSeed: int = 4,
) -> tuple[str, str]:
    """Small stored dataset for the end-to-end baseline tests."""
    return generateDataset(
        iN=iN,
        fSigma=fSigma,
        iNR=16,
        fPNear=0.0,
        splitFrac=splitFrac,
        iSeed=iSeed,
        sOutDir=str(sDir),
    )


def _tinyBaseline(sDb: str, sNpy: str, sOutDir: str, iSeed: int = 21) -> dict:
    """Short baseline run on the 3 default test-split shadows."""
    return runBaseline(
        sDb,
        sNpy,
        iSeed=iSeed,
        iNW=8,
        iNSteps=60,
        iBurnIn=10,
        iNChains=4,
        sOutDir=sOutDir,
    )


def testRunBaselineWritesTheReportAndTheCornerPlots(tmp_path: Path) -> None:
    sDb, sNpy = _smallDataset(tmp_path / "ds")
    sOut = tmp_path / "out"

    report = _tinyBaseline(sDb, sNpy, str(sOut))

    sJson = sOut / "diagnostics.json"
    assert sJson.is_file()
    dictDisk = json.loads(sJson.read_text())
    assert set(dictDisk) == {"config", "shadows"}
    assert dictDisk["config"] == report["config"]
    assert dictDisk["config"]["sigma"] == pytest.approx(0.1)
    assert dictDisk["config"]["N_r"] == 16
    assert len(dictDisk["shadows"]) == 3

    _, _, arrSplit, _ = loadDataset(sDb, sNpy)
    arrTest = np.where(arrSplit == 2)[0]
    assert report["config"]["shadows"] == arrTest[:3].tolist()

    for iIdx in report["config"]["shadows"]:
        sPng = sOut / f"corner_{iIdx}.png"
        assert sPng.is_file()
        assert sPng.stat().st_size > 0

    for dictShadow in report["shadows"]:
        assert set(dictShadow) >= {
            "index",
            "true",
            "tau",
            "nEff",
            "rhat",
            "converged",
            "coverage",
            "hdi",
        }
        assert isinstance(dictShadow["converged"], bool)
        # computed and reported per parameter, never gated on all-pass
        assert set(dictShadow["coverage"]) == {"Q", "l", "a"}
        assert all(isinstance(b, bool) for b in dictShadow["coverage"].values())
        assert set(dictShadow["hdi"]) == {"Q", "l", "a"}
        for fLo, fHi in dictShadow["hdi"].values():
            assert fLo <= fHi


def testRunBaselineIsDeterministicUnderTheSameSeed(tmp_path: Path) -> None:
    sDb, sNpy = _smallDataset(tmp_path / "ds")

    _tinyBaseline(sDb, sNpy, str(tmp_path / "run1"))
    _tinyBaseline(sDb, sNpy, str(tmp_path / "run2"))

    bSame = (tmp_path / "run1" / "diagnostics.json").read_bytes() == (
        tmp_path / "run2" / "diagnostics.json"
    ).read_bytes()
    assert bSame


def testRunBaselineRejectsANoiselessDataset(tmp_path: Path) -> None:
    sDb, sNpy = _smallDataset(tmp_path / "ds", fSigma=0.0)

    with pytest.raises(ValueError, match="must be > 0"):
        _tinyBaseline(sDb, sNpy, str(tmp_path / "out"))


def testRunBaselineRejectsATestSplitWithFewerThanThreeSamples(
    tmp_path: Path,
) -> None:
    # N = 10 with (0.8, 0.1, 0.1) leaves a single test sample
    sDb, sNpy = _smallDataset(tmp_path / "ds", iN=10, splitFrac=(0.8, 0.1, 0.1))

    with pytest.raises(ValueError, match="at least 3"):
        _tinyBaseline(sDb, sNpy, str(tmp_path / "out"))
