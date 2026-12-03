#!/usr/bin/env python3
#
# Noise models

import numpy as np
from numpy.typing import NDArray

from knn_shadow.shadow import stereographicProjection


def applyNoise(
    arrAngles: NDArray[np.float64],
    fSigma: float,
    rng: np.random.Generator,
) -> NDArray[np.float64]:
    """Add Gaussian noise to (theta, psi) and return (x, y, theta', psi', r_p)."""
    if fSigma < 0.0:
        raise ValueError(f"fSigma must be non-negative, got fSigma={fSigma}.")
    arrIn = np.asarray(arrAngles, dtype=np.float64)
    thArr = arrIn[..., 0]
    psiArr = arrIn[..., 1]
    rpArr = arrIn[..., 2]

    # Zero noise skips the draw, so the noise stream stays untouched.
    if fSigma == 0.0:
        thNoisy, psiNoisy = thArr, psiArr
    else:
        arrEps = rng.normal(0.0, fSigma, size=arrIn.shape[:-1] + (2,))
        thNoisy = thArr + arrEps[..., 0]  # un-clamped
        psiNoisy = np.mod(psiArr + arrEps[..., 1], 2.0 * np.pi)

    fX, fY = stereographicProjection(thNoisy, psiNoisy)
    return np.stack([fX, fY, thNoisy, psiNoisy, rpArr], axis=-1)
