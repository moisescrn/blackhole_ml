#!/usr/bin/env python3
#
# Functions used to generate and store the data set with SQLite helpers

import os
import re
import sqlite3
from collections.abc import Sequence

import numpy as np
from numpy.typing import NDArray

from knn_shadow.metric import R_O_FACTOR, delta
from knn_shadow.noise import applyNoise
from knn_shadow.shadow import shadowBoundaryBatch


def _makeRngs( # random number generator (RNG)
    iSeed: int,
) -> tuple[np.random.Generator, np.random.Generator, np.random.Generator]:
    """Spawn sampler, noise and split generators from one master seed."""
    fRootSeq = np.random.SeedSequence(iSeed)
    arrChild = fRootSeq.spawn(3)
    return (
        np.random.default_rng(arrChild[0]),
        np.random.default_rng(arrChild[1]),
        np.random.default_rng(arrChild[2]),
    )


def _nearSpin(
    fAMax: NDArray[np.float64],
    kArr: NDArray[np.int64],
) -> NDArray[np.float64]:
    """Map atom indices 0-3 to the four near-singular spins."""
    fAMaxArr = np.asarray(fAMax, dtype=np.float64)
    kInt = np.asarray(kArr, dtype=np.int64)
    fMag = np.where(kInt >= 2, 999.0 * fAMaxArr / 1000.0, fAMaxArr / 1000.0)
    fSign = np.where(kInt % 2 == 0, -1.0, 1.0)
    return fSign * fMag


def _safetyNetSpin(
    aArr: NDArray[np.float64],
    fAMaxArr: NDArray[np.float64],
) -> NDArray[np.float64]:
    """Push exactly singular spins to their near-singular neighbours."""
    aIn = np.asarray(aArr, dtype=np.float64)
    fAMaxIn = np.asarray(fAMaxArr, dtype=np.float64)
    arrOut = np.where(aIn == 0.0, fAMaxIn / 1000.0, aIn)
    arrOut = np.where(aIn == fAMaxIn, 999.0 * fAMaxIn / 1000.0, arrOut)
    arrOut = np.where(aIn == -fAMaxIn, -999.0 * fAMaxIn / 1000.0, arrOut)
    return arrOut


def _admissibleMask(
    mArr: NDArray[np.float64],
    QArr: NDArray[np.float64],
    aArr: NDArray[np.float64],
    lArr: NDArray[np.float64],  # noqa: E741
) -> NDArray[np.bool_]:
    """Boolean mask of parameter sets the forward model accepts."""
    mIn = np.asarray(mArr, dtype=np.float64)
    QIn = np.asarray(QArr, dtype=np.float64)
    aIn = np.asarray(aArr, dtype=np.float64)
    lIn = np.asarray(lArr, dtype=np.float64)
    fAMaxSq = mIn**2 + lIn**2 - QIn**2
    fAMax = np.sqrt(np.maximum(fAMaxSq, 0.0))
    fDeltaO = delta(R_O_FACTOR * mIn, mIn, QIn, aIn, lIn)
    return (
        (mIn > 0.0)
        & (fAMaxSq > 0.0)
        & (aIn**2 <= fAMaxSq)
        & (aIn != 0.0)
        & (np.abs(aIn) != fAMax)
        & (fDeltaO > 0.0)
    )


def _sampleGroup(
    iWant: int,
    bNear: bool,
    rng: np.random.Generator,
) -> NDArray[np.float64]:
    """Draw `iWant` admissible sets of one spin class by chunked resampling."""
    arrOut = np.empty((0, 4), dtype=np.float64)
    while arrOut.shape[0] < iWant:
        iNeed = iWant - arrOut.shape[0]
        iCand = int(np.ceil(1.5 * iNeed)) + 32
        mArr = np.exp(rng.uniform(np.log(0.5), np.log(5.0), iCand))
        QArr = rng.uniform(-1.0, 1.0, iCand)
        lArr = rng.uniform(-2.0, 2.0, iCand)  # noqa: E741
        fAMaxSq = mArr**2 + lArr**2 - QArr**2
        # never hand a negative bound to the rng
        fAMaxSafe = np.sqrt(np.maximum(fAMaxSq, 0.0))
        if bNear:
            kArr = rng.integers(0, 4, iCand)
            aArr = _nearSpin(fAMaxSafe, kArr)
        else:
            aArr = rng.uniform(-fAMaxSafe, fAMaxSafe)
            aArr = _safetyNetSpin(aArr, fAMaxSafe)
        bOk = _admissibleMask(mArr, QArr, aArr, lArr)
        arrOk = np.stack([mArr, QArr, aArr, lArr], axis=1)[bOk][:iNeed]
        arrOut = np.concatenate([arrOut, arrOk], axis=0)
    return arrOut


def sampleParameters(
    iN: int,
    fPNear: float,
    rng: np.random.Generator,
) -> tuple[NDArray[np.float64], NDArray[np.bool_]]:
    """Mixture prior: uniform spins first, near-singular spins last."""
    if iN < 1:
        raise ValueError(f"sampleParameters requires at least 1 sample, got {iN}.")
    iNNear = max(1, round(fPNear * iN))
    iNUniform = iN - iNNear
    arrUniform = _sampleGroup(iNUniform, False, rng)
    arrNear = _sampleGroup(iNNear, True, rng)
    arrParams = np.concatenate([arrUniform, arrNear], axis=0)
    arrIsNear = np.concatenate(
        [np.zeros(iNUniform, dtype=bool), np.ones(iNNear, dtype=bool)]
    )
    return arrParams, arrIsNear


def _parseFailedRows(fErr: RuntimeError) -> NDArray[np.int64]:
    """Extract the failing row indices from a forward-model RuntimeError."""
    objMatch = re.search(r"row\(s\) \[(.*?)\]", str(fErr))
    if objMatch is None:
        raise RuntimeError(f"Cannot parse failing rows from '{fErr}'.") from fErr
    lstIdx = [int(sTok.strip()) for sTok in objMatch.group(1).split(",")]
    return np.array(lstIdx, dtype=np.int64)


def _computeBoundaries(
    arrParams: NDArray[np.float64],
    arrIsNear: NDArray[np.bool_],
    iNR: int,
    rngSampler: np.random.Generator,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """One batch forward-model call, resampling only the rows that fail.

    Returns the final (possibly resampled) parameters and their angles.
    """
    arrCur = arrParams.copy()
    boolNear = np.asarray(arrIsNear, dtype=np.bool_)
    for _ in range(10):
        try:
            arrAngles = shadowBoundaryBatch(arrCur, iNR, project=False)
            return arrCur, arrAngles
        except RuntimeError as fErr:
            idxBad = _parseFailedRows(fErr)
            bBadNear = boolNear[idxBad]
            idxBadNear = idxBad[bBadNear]
            idxBadUnif = idxBad[~bBadNear]
            # keep each failing row in its own spin class
            arrCur[idxBadNear] = _sampleGroup(len(idxBadNear), True, rngSampler)
            arrCur[idxBadUnif] = _sampleGroup(len(idxBadUnif), False, rngSampler)
    raise RuntimeError(f"Forward model failed after 10 retries for rows {idxBad}.")


def _validateSplitFrac(splitFrac: Sequence[float]) -> NDArray[np.float64]:
    """Return the fractions as an array after checking length, sign and sum."""
    arrFrac = np.asarray(splitFrac, dtype=np.float64)
    if arrFrac.shape != (3,):
        raise ValueError(
            f"splitFrac must hold exactly 3 fractions, got shape {arrFrac.shape}."
        )
    if np.any(arrFrac < 0.0):
        raise ValueError(f"splitFrac fractions must be non-negative, got {arrFrac}.")
    if not np.isclose(np.sum(arrFrac), 1.0):
        raise ValueError(
            f"splitFrac fractions must sum to 1, got {np.sum(arrFrac)}."
        )
    return arrFrac


def splitAssign(
    iN: int,
    rng: np.random.Generator,
    splitFrac: Sequence[float] = (0.8, 0.1, 0.1),
) -> NDArray[np.int64]:
    """Seeded permutation split with caller fractions: 0=train, 1=val, 2=test."""
    arrFrac = _validateSplitFrac(splitFrac)
    iTrain = int(np.floor(arrFrac[0] * iN))
    iVal = int(np.floor(arrFrac[1] * iN))
    iTest = iN - iTrain - iVal
    if min(iTrain, iVal, iTest) < 1:
        raise ValueError(
            "Split requires all three subsets to be non-empty: "
            f"N={iN} gives train/val/test = {iTrain}/{iVal}/{iTest}."
        )
    arrPerm = rng.permutation(iN)
    arrSplit = np.empty(iN, dtype=np.int64)
    arrSplit[arrPerm[:iTrain]] = 0  # train
    arrSplit[arrPerm[iTrain : iTrain + iVal]] = 1  # val
    arrSplit[arrPerm[iTrain + iVal :]] = 2  # test takes the remainder
    return arrSplit


def storeDataset(
    sOutDir: str,
    arrParams: NDArray[np.float64],
    arrBoundary: NDArray[np.float64],
    arrSplit: NDArray[np.int64],
    iSeed: int,
    fSigma: float,
    iNR: int,
    fPNear: float,
    bOverwrite: bool,
) -> tuple[str, str]:
    """Write the boundary array plus one metadata row per sample."""
    os.makedirs(sOutDir, exist_ok=True)
    sDbPath = os.path.join(sOutDir, "dataset.db")
    sNpyPath = os.path.join(sOutDir, "shadows.npy")
    if not bOverwrite and (os.path.exists(sDbPath) or os.path.exists(sNpyPath)):
        raise FileExistsError(
            f"Dataset already exists in '{sOutDir}'. "
            "Pass bOverwrite=True to replace it."
        )

    arrParamsIn = np.asarray(arrParams, dtype=np.float64)
    arrSplitIn = np.asarray(arrSplit, dtype=np.int64)
    iN = int(arrParamsIn.shape[0])
    stSplitLabels = ("train", "val", "test")
    if bOverwrite and os.path.exists(sDbPath):
        os.remove(sDbPath)  # drop the stale metadata of the replaced dataset

    np.save(sNpyPath, np.asarray(arrBoundary, dtype=np.float64))
    lstRows = [
        (
            iIdx,
            float(mVal),
            float(QVal),
            float(aVal),
            float(lVal),  # noqa: E741
            stSplitLabels[int(iSplit)],
            int(iSeed),
            iN,
            float(fSigma),
            int(iNR),
            float(fPNear),
        )
        for iIdx, ((mVal, QVal, aVal, lVal), iSplit) in enumerate(
            zip(arrParamsIn, arrSplitIn, strict=True)
        )
    ]

    objConn = sqlite3.connect(sDbPath)
    try:
        objConn.execute(
            """
            CREATE TABLE samples (
                id INTEGER PRIMARY KEY,
                m REAL NOT NULL,
                Q REAL NOT NULL,
                a REAL NOT NULL,
                l REAL NOT NULL,
                split TEXT NOT NULL,
                seed INTEGER NOT NULL,
                N INTEGER NOT NULL,
                sigma REAL NOT NULL,
                N_r INTEGER NOT NULL,
                pNear REAL NOT NULL
            )
            """
        )
        objConn.executemany(
            "INSERT INTO samples VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            lstRows,
        )
        objConn.commit()
    finally:
        objConn.close()
    return sDbPath, sNpyPath


def loadDataset(
    sDbPath: str,
    sNpyPath: str,
) -> tuple[
    NDArray[np.float64],
    NDArray[np.float64],
    NDArray[np.int64],
    dict,
]:
    """Reload the bulk boundary array plus the per-sample metadata."""
    arrBoundary = np.load(sNpyPath)
    if arrBoundary.ndim != 3:
        raise ValueError(
            f"Boundary array in '{sNpyPath}' must be 3-D, got shape "
            f"{arrBoundary.shape}."
        )

    objConn = sqlite3.connect(sDbPath)
    try:
        lstRows = objConn.execute(
            "SELECT id, m, Q, a, l, split, seed, N, sigma, N_r, pNear "
            "FROM samples ORDER BY id"
        ).fetchall()
    finally:
        objConn.close()

    if len(lstRows) != arrBoundary.shape[0]:
        raise ValueError(
            f"Metadata/boundary row count mismatch: {len(lstRows)} rows in "
            f"'{sDbPath}' vs {arrBoundary.shape[0]} in '{sNpyPath}'."
        )
    if not lstRows:
        raise ValueError(f"Dataset in '{sDbPath}' holds no samples.")

    iNR = int(lstRows[0][9])
    iExpected = 2 * iNR - 2
    if iExpected != arrBoundary.shape[1]:
        raise ValueError(
            f"Boundary point count mismatch: 2·N_r−2 = {iExpected} from N_r = "
            f"{iNR}, but '{sNpyPath}' has {arrBoundary.shape[1]} points."
        )

    dictLabelToCode = {"train": 0, "val": 1, "test": 2}
    arrParams = np.array(
        [[fM, fQ, fA, fL] for _, fM, fQ, fA, fL, *_ in lstRows], dtype=np.float64
    )
    arrSplit = np.array(
        [dictLabelToCode[stLabel] for *_, stLabel, _, _, _, _, _ in lstRows],
        dtype=np.int64,
    )
    _, _, _, _, _, _, iSeed, iN, fSigma, _, fPNear = lstRows[0]
    cfgDict = {
        "seed": int(iSeed),
        "N": int(iN),
        "sigma": float(fSigma),
        "N_r": iNR,
        "pNear": float(fPNear),
    }
    return arrParams, arrBoundary, arrSplit, cfgDict


def _validateConfig(
    iN: int,
    iNR: int,
    fSigma: float,
    fPNear: float,
    splitFrac: Sequence[float] = (0.8, 0.1, 0.1),
) -> None:
    """Reject dataset configurations the pipeline cannot honour."""
    if iN < 10:
        raise ValueError(f"Dataset requires at least 10 samples, got {iN}.")
    if iNR < 3:
        raise ValueError(f"Dataset requires N_r >= 3, got N_r={iNR}.")
    if fSigma < 0.0:
        raise ValueError(f"fSigma must be non-negative, got fSigma={fSigma}.")
    if not 0.0 <= fPNear <= 1.0:
        raise ValueError(f"pNear must lie in [0, 1], got pNear={fPNear}.")
    _validateSplitFrac(splitFrac)


def generateDataset(
    iN: int,
    fSigma: float,
    iNR: int = 128,
    fPNear: float = 0.05,
    splitFrac: Sequence[float] = (0.8, 0.1, 0.1),
    iSeed: int = 0,
    sOutDir: str = "dataset",
    bOverwrite: bool = False,
) -> tuple[str, str]:
    """Sample parameters, compute noisy boundaries, split and store them.

    Bit-for-bit reproducibility is guaranteed only within the same environment
    (Python, NumPy and pseudo-random-generator versions).
    """
    _validateConfig(iN, iNR, fSigma, fPNear, splitFrac)
    sDbPath = os.path.join(sOutDir, "dataset.db")
    sNpyPath = os.path.join(sOutDir, "shadows.npy")
    # fail fast before the expensive sampling path
    if not bOverwrite and (os.path.exists(sDbPath) or os.path.exists(sNpyPath)):
        raise FileExistsError(
            f"Dataset already exists in '{sOutDir}'. "
            "Pass bOverwrite=True to replace it."
        )

    rngSampler, rngNoise, rngSplit = _makeRngs(iSeed)
    arrParams, arrIsNear = sampleParameters(iN, fPNear, rngSampler)
    arrParams, arrAngles = _computeBoundaries(arrParams, arrIsNear, iNR, rngSampler)
    arrBoundary = applyNoise(arrAngles, fSigma, rngNoise)
    arrSplit = splitAssign(iN, rngSplit, splitFrac)
    return storeDataset(
        sOutDir,
        arrParams,
        arrBoundary,
        arrSplit,
        iSeed,
        fSigma,
        iNR,
        fPNear,
        bOverwrite,
    )
