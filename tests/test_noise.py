import numpy as np
import pytest

from knn_shadow.noise import applyNoise
from knn_shadow.shadow import stereographicProjection

TWO_PI = 2.0 * np.pi


def makeAngles(iN: int = 5, iNR: int = 9, iSeed: int = 0) -> np.ndarray:
    """Synthetic boundary angles (theta, psi, r_p), theta inside (0, pi/2)."""
    rng = np.random.default_rng(iSeed)
    iPoints = 2 * iNR - 2
    thArr = rng.uniform(0.05, 0.5 * np.pi - 0.05, size=(iN, iPoints))
    psiArr = rng.uniform(0.0, TWO_PI, size=(iN, iPoints))
    rpArr = rng.uniform(1.0, 5.0, size=(iN, iPoints))
    return np.stack([thArr, psiArr, rpArr], axis=-1)


def wrappedResidual(
    arrNoisy: np.ndarray,
    arrRaw: np.ndarray,
) -> np.ndarray:
    """Signed angular residual folded into [-pi, pi)."""
    return np.mod(arrNoisy - arrRaw + np.pi, TWO_PI) - np.pi


def testNegativeSigmaRaises() -> None:
    arrAngles = makeAngles()
    with pytest.raises(ValueError):
        applyNoise(arrAngles, -0.1, np.random.default_rng(0))


def testZeroSigmaProjectsRawAngles() -> None:
    arrAngles = makeAngles()
    arrOut = applyNoise(arrAngles, 0.0, np.random.default_rng(0))
    assert arrOut.shape == (5, 16, 5)
    np.testing.assert_array_equal(arrOut[..., 2], arrAngles[..., 0])
    np.testing.assert_array_equal(arrOut[..., 3], arrAngles[..., 1])
    np.testing.assert_array_equal(arrOut[..., 4], arrAngles[..., 2])
    fX, fY = stereographicProjection(arrAngles[..., 0], arrAngles[..., 1])
    np.testing.assert_array_equal(arrOut[..., 0], fX)
    np.testing.assert_array_equal(arrOut[..., 1], fY)


def testZeroSigmaConsumesNoNoise() -> None:
    arrAngles = makeAngles()
    rngUsed = np.random.default_rng(7)
    applyNoise(arrAngles, 0.0, rngUsed)
    rngFresh = np.random.default_rng(7)
    assert rngUsed.random() == rngFresh.random()


def testRpNotNoised() -> None:
    arrAngles = makeAngles()
    arrOut = applyNoise(arrAngles, 0.05, np.random.default_rng(1))
    np.testing.assert_array_equal(arrOut[..., 4], arrAngles[..., 2])


def testProjectionUsesStoredAngles() -> None:
    arrAngles = makeAngles()
    arrOut = applyNoise(arrAngles, 0.1, np.random.default_rng(2))
    fX, fY = stereographicProjection(arrOut[..., 2], arrOut[..., 3])
    np.testing.assert_array_equal(arrOut[..., 0], fX)
    np.testing.assert_array_equal(arrOut[..., 1], fY)


def testPsiWrappedIntoRange() -> None:
    arrAngles = makeAngles()
    arrAngles[..., 1] = 0.0
    arrOut = applyNoise(arrAngles, 0.5, np.random.default_rng(3))
    psiNoisy = arrOut[..., 3]
    assert np.all(psiNoisy >= 0.0)
    assert np.all(psiNoisy < TWO_PI)
    assert np.any(psiNoisy > np.pi)


def testThetaStoredUnclamped() -> None:
    arrAngles = makeAngles(iN=20, iNR=9, iSeed=5)
    arrAngles[..., 0] = 0.5 * np.pi - 0.01
    arrAngles[:10, ..., 0] = 0.01
    arrOut = applyNoise(arrAngles, 0.3, np.random.default_rng(4))
    thNoisy = arrOut[..., 2]
    assert np.any(thNoisy[:10] < 0.0)
    assert np.any(thNoisy[10:] > 0.5 * np.pi)
    # theta' = theta + eps exactly: a constant theta shift shifts theta' by it.
    arrShift = arrAngles.copy()
    arrShift[..., 0] = arrAngles[..., 0] - 0.02
    arrOutShift = applyNoise(arrShift, 0.3, np.random.default_rng(4))
    np.testing.assert_allclose(
        arrOut[..., 2] - arrOutShift[..., 2], 0.02, rtol=0.0, atol=1e-12
    )


def testResidualsZeroMeanSigmaStd() -> None:
    arrAngles = makeAngles(iN=200, iNR=65, iSeed=6)
    fSigma = 0.05
    arrOut = applyNoise(arrAngles, fSigma, np.random.default_rng(8))
    thDelta = arrOut[..., 2] - arrAngles[..., 0]
    psiDelta = wrappedResidual(arrOut[..., 3], arrAngles[..., 1])
    assert thDelta.mean() == pytest.approx(0.0, abs=1e-3)
    assert thDelta.std() == pytest.approx(fSigma, rel=0.03)
    assert psiDelta.mean() == pytest.approx(0.0, abs=1e-3)
    assert psiDelta.std() == pytest.approx(fSigma, rel=0.03)


def testSameSeedIdentical() -> None:
    arrAngles = makeAngles()
    arrA = applyNoise(arrAngles, 0.1, np.random.default_rng(11))
    arrB = applyNoise(arrAngles, 0.1, np.random.default_rng(11))
    np.testing.assert_array_equal(arrA, arrB)


def testDifferentSeedDiffers() -> None:
    arrAngles = makeAngles()
    arrA = applyNoise(arrAngles, 0.1, np.random.default_rng(11))
    arrB = applyNoise(arrAngles, 0.1, np.random.default_rng(12))
    assert not np.array_equal(arrA, arrB)
    np.testing.assert_array_equal(arrA[..., 4], arrB[..., 4])


def testShapePreserved() -> None:
    for fSigma in (0.0, 0.02):
        arrOut = applyNoise(
            makeAngles(iN=3, iNR=4), fSigma, np.random.default_rng(0)
        )
        assert arrOut.shape == (3, 6, 5)
        assert arrOut.dtype == np.float64
