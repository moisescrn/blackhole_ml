import sqlite3
from pathlib import Path

import numpy as np
import pytest
from numpy.random import SeedSequence

import knn_shadow.data_generation as dg
from knn_shadow.data_generation import (
    _admissibleMask,
    _computeBoundaries,
    _makeRngs,
    _nearSpin,
    _parseFailedRows,
    _safetyNetSpin,
    _validateConfig,
    generateDataset,
    loadDataset,
    sampleParameters,
    splitAssign,
    storeDataset,
)
from knn_shadow.metric import validateParametersBatch
from knn_shadow.shadow import shadowBoundaryBatch


def nearAtomCandidates(
    mArr: np.ndarray, QArr: np.ndarray, lArr: np.ndarray
) -> np.ndarray:
    """(B, 4) near-singular atoms built from each row's own m, Q, l."""
    fAMax = np.sqrt(np.maximum(mArr**2 + lArr**2 - QArr**2, 0.0))
    arrAtoms = np.stack(
        [
            -fAMax / 1000.0,
            fAMax / 1000.0,
            -999.0 * fAMax / 1000.0,
            999.0 * fAMax / 1000.0,
        ],
        axis=1,
    )
    return arrAtoms


def testMakeRngsSameSeedIdenticalStreams() -> None:
    rngA = _makeRngs(1234)
    rngB = _makeRngs(1234)
    for rA, rB in zip(rngA, rngB, strict=True):
        np.testing.assert_array_equal(rA.random(32), rB.random(32))


def testMakeRngsDifferentSeedDiffers() -> None:
    rngA = _makeRngs(1)
    rngB = _makeRngs(2)
    for rA, rB in zip(rngA, rngB, strict=True):
        assert not np.array_equal(rA.random(32), rB.random(32))


def testMakeRngsFollowsSeedSequenceSpawnOrder() -> None:
    arrChild = SeedSequence(7).spawn(3)
    rngSampler, rngNoise, rngSplit = _makeRngs(7)
    for rngOut, seqChild in zip(
        (rngSampler, rngNoise, rngSplit), arrChild, strict=True
    ):
        arrExpected = np.random.default_rng(seqChild).random(16)
        np.testing.assert_array_equal(rngOut.random(16), arrExpected)


def testMakeRngsStreamsAreDistinct() -> None:
    rngSampler, rngNoise, rngSplit = _makeRngs(0)
    arrSampler = rngSampler.random(16)
    arrNoise = rngNoise.random(16)
    arrSplit = rngSplit.random(16)
    assert not np.array_equal(arrSampler, arrNoise)
    assert not np.array_equal(arrSampler, arrSplit)
    assert not np.array_equal(arrNoise, arrSplit)


def testNearSpinAtoms() -> None:
    fAMax = np.array([2.0])
    kArr = np.array([0, 1, 2, 3], dtype=np.int64)
    arrOut = _nearSpin(fAMax, kArr)
    arrExpected = np.array(
        [-2.0 / 1000.0, 2.0 / 1000.0, -999.0 * 2.0 / 1000.0, 999.0 * 2.0 / 1000.0]
    )
    np.testing.assert_array_equal(arrOut, arrExpected)


def testNearSpinVectorizedOverAmax() -> None:
    fAMax = np.array([1.0, 2.0, 0.5, 4.0])
    kArr = np.array([1, 3, 0, 2], dtype=np.int64)
    arrExpected = np.array(
        [1.0 / 1000.0, 999.0 * 2.0 / 1000.0, -0.5 / 1000.0, -999.0 * 4.0 / 1000.0]
    )
    np.testing.assert_array_equal(_nearSpin(fAMax, kArr), arrExpected)


def testSafetyNetSpinMapsSingularValues() -> None:
    fAMaxArr = np.array([2.0, 2.0, 2.0, 2.0])
    aArr = np.array([0.0, 2.0, -2.0, 0.4])
    arrExpected = np.array(
        [2.0 / 1000.0, 999.0 * 2.0 / 1000.0, -999.0 * 2.0 / 1000.0, 0.4]
    )
    np.testing.assert_array_equal(_safetyNetSpin(aArr, fAMaxArr), arrExpected)


def testSafetyNetSpinUsesPerRowAmax() -> None:
    fAMaxArr = np.array([1.0, 3.0, 0.5])
    aArr = np.array([0.0, 3.0, -0.5])
    arrExpected = np.array(
        [1.0 / 1000.0, 999.0 * 3.0 / 1000.0, -999.0 * 0.5 / 1000.0]
    )
    np.testing.assert_array_equal(_safetyNetSpin(aArr, fAMaxArr), arrExpected)


def testAdmissibleMaskFlagsConstructedInvalidRows() -> None:
    mArr = np.array([1.0, 1.0, 1.0])
    QArr = np.array([2.0, 0.0, 0.3])
    aArr = np.array([0.5, 0.001, 0.4])
    lArr = np.array([0.0, 5.0, 0.2])
    arrMask = _admissibleMask(mArr, QArr, aArr, lArr)
    assert arrMask.dtype == np.bool_
    assert arrMask.tolist() == [False, False, True]


def testAdmissibleMaskRejectsSingularSpins() -> None:
    mArr = np.array([1.0, 1.0])
    QArr = np.array([0.0, 0.0])
    fAMax = np.sqrt(1.0)
    aArr = np.array([0.0, fAMax])
    lArr = np.array([0.0, 0.0])
    arrMask = _admissibleMask(mArr, QArr, aArr, lArr)
    assert arrMask.tolist() == [False, False]


@pytest.mark.parametrize("iN", [0, -1])
def testSampleParametersRaisesBelowOne(iN: int) -> None:
    with pytest.raises(ValueError, match="at least 1"):
        sampleParameters(iN, 0.05, _makeRngs(0)[0])


def testSampleParametersShapeAndColumns() -> None:
    rng = _makeRngs(0)[0]
    arrParams, arrIsNear = sampleParameters(200, 0.05, rng)
    assert arrParams.shape == (200, 4)
    assert arrParams.dtype == np.float64
    assert arrIsNear.shape == (200,)
    assert arrIsNear.dtype == np.bool_


def testSampleParametersPriorRanges() -> None:
    rng = _makeRngs(11)[0]
    arrParams, _ = sampleParameters(400, 0.05, rng)
    mArr = arrParams[:, 0]
    QArr = arrParams[:, 1]
    lArr = arrParams[:, 3]
    assert np.all((mArr >= 0.5) & (mArr <= 5.0))
    assert np.all((QArr >= -1.0) & (QArr <= 1.0))
    assert np.all((lArr >= -2.0) & (lArr <= 2.0))


def testSampleParametersNearCount() -> None:
    rng = _makeRngs(3)[0]
    iN = 200
    fPNear = 0.05
    _, arrIsNear = sampleParameters(iN, fPNear, rng)
    iNear = max(1, round(fPNear * iN))
    assert int(arrIsNear.sum()) == iNear
    assert int((~arrIsNear).sum()) == iN - iNear


def testSampleParametersNearAtomsAndUniformBound() -> None:
    rng = _makeRngs(5)[0]
    arrParams, arrIsNear = sampleParameters(300, 0.05, rng)
    arrNear = arrParams[arrIsNear]
    arrAtoms = nearAtomCandidates(arrNear[:, 0], arrNear[:, 1], arrNear[:, 3])
    assert np.all(np.any(arrAtoms == arrNear[:, 2:3], axis=1))
    arrUniform = arrParams[~arrIsNear]
    fAMaxSq = arrUniform[:, 0] ** 2 + arrUniform[:, 3] ** 2 - arrUniform[:, 1] ** 2
    fAMax = np.sqrt(np.maximum(fAMaxSq, 0.0))
    assert np.all(np.abs(arrUniform[:, 2]) < fAMax)


def testSampleParametersAllAdmissible() -> None:
    rng = _makeRngs(7)[0]
    arrParams, _ = sampleParameters(200, 0.05, rng)
    validateParametersBatch(arrParams)


def testSampleParametersReproducible() -> None:
    arrA, boolA = sampleParameters(120, 0.05, _makeRngs(42)[0])
    arrB, boolB = sampleParameters(120, 0.05, _makeRngs(42)[0])
    np.testing.assert_array_equal(arrA, arrB)
    np.testing.assert_array_equal(boolA, boolB)
    arrC, _ = sampleParameters(120, 0.05, _makeRngs(43)[0])
    assert not np.array_equal(arrA, arrC)


def testSampleParametersRejectionsDoNotDrainNearGroup(monkeypatch) -> None:
    def fakeMask(mArr, QArr, aArr, lArr):
        arrMask = _admissibleMask(mArr, QArr, aArr, lArr)
        arrMask[0] = False  # force one extra rejection per chunk
        return arrMask

    monkeypatch.setattr(dg, "_admissibleMask", fakeMask)
    iN = 200
    fPNear = 0.05
    arrParams, arrIsNear = sampleParameters(iN, fPNear, _makeRngs(9)[0])
    iNear = max(1, round(fPNear * iN))
    assert int(arrIsNear.sum()) == iNear
    arrNear = arrParams[arrIsNear]
    arrAtoms = nearAtomCandidates(arrNear[:, 0], arrNear[:, 1], arrNear[:, 3])
    assert np.all(np.any(arrAtoms == arrNear[:, 2:3], axis=1))
    validateParametersBatch(arrParams)


def makeValidParams(iN: int, iSeed: int) -> np.ndarray:
    """Admissible (N, 4) parameter rows, all from the uniform spin class."""
    arrParams, _ = sampleParameters(iN, 0.05, _makeRngs(iSeed)[0])
    return arrParams


def testParseFailedRowsExtractsIndices() -> None:
    fErr = RuntimeError("Photon-orbit batch root solve failed for row(s) [1, 3, 7].")
    arrIdx = _parseFailedRows(fErr)
    assert arrIdx.dtype == np.int64
    np.testing.assert_array_equal(arrIdx, np.array([1, 3, 7]))
    fSingle = RuntimeError("Photon-orbit root solve failed for row(s) [0].")
    assert _parseFailedRows(fSingle).tolist() == [0]


def testParseFailedRowsRaisesWithoutPattern() -> None:
    with pytest.raises(RuntimeError, match="Cannot parse"):
        _parseFailedRows(RuntimeError("something else failed entirely"))


def testComputeBoundariesRetriesOnlyFailedRows(monkeypatch) -> None:
    iN = 5
    iNR = 4
    arrParams = makeValidParams(iN, 2)
    arrIsNear = np.zeros(iN, dtype=np.bool_)
    arrSeen: list[np.ndarray] = []

    def fakeBoundary(arrIn, nR=128, project=True):
        arrSeen.append(np.array(arrIn, copy=True))
        if len(arrSeen) == 1:
            raise RuntimeError(
                "Photon-orbit batch root solve failed for row(s) [0, 2]."
            )
        return np.full((arrIn.shape[0], 2 * nR - 2, 3), float(len(arrSeen)))

    monkeypatch.setattr(dg, "shadowBoundaryBatch", fakeBoundary)
    arrParamsOut, arrAngles = _computeBoundaries(
        arrParams, arrIsNear, iNR, _makeRngs(2)[0]
    )

    assert len(arrSeen) == 2
    assert arrAngles.shape == (iN, 2 * iNR - 2, 3)
    np.testing.assert_array_equal(arrAngles, 2.0)
    np.testing.assert_array_equal(arrSeen[0], arrParams)
    np.testing.assert_array_equal(arrSeen[1][[1, 3, 4]], arrParams[[1, 3, 4]])
    assert not np.array_equal(arrSeen[1][[0, 2]], arrParams[[0, 2]])
    # the returned parameters are the ones the successful call actually used
    np.testing.assert_array_equal(arrParamsOut, arrSeen[1])


def testComputeBoundariesResamplePreservesSpinClass(monkeypatch) -> None:
    iN = 6
    iNR = 3
    arrParams = makeValidParams(iN, 4)
    arrIsNear = np.array([True, False, True, False, False, True])
    arrSeen: list[np.ndarray] = []

    def fakeBoundary(arrIn, nR=128, project=True):
        arrSeen.append(np.array(arrIn, copy=True))
        if len(arrSeen) == 1:
            raise RuntimeError(
                "Photon-orbit batch root solve failed for row(s) [0, 2]."
            )
        return np.zeros((arrIn.shape[0], 2 * nR - 2, 3))

    monkeypatch.setattr(dg, "shadowBoundaryBatch", fakeBoundary)
    arrParamsOut, _ = _computeBoundaries(arrParams, arrIsNear, iNR, _makeRngs(4)[0])

    arrSecond = arrSeen[1]
    arrNearRows = arrSecond[[0, 2]]
    arrAtoms = nearAtomCandidates(
        arrNearRows[:, 0], arrNearRows[:, 1], arrNearRows[:, 3]
    )
    assert np.all(np.any(arrAtoms == arrNearRows[:, 2:3], axis=1))
    np.testing.assert_array_equal(arrSecond[[1, 3, 4, 5]], arrParams[[1, 3, 4, 5]])
    np.testing.assert_array_equal(arrParamsOut, arrSecond)


def testComputeBoundariesRaisesAfterTenAttempts(monkeypatch) -> None:
    iN = 4
    iNR = 3
    arrParams = makeValidParams(iN, 6)
    arrIsNear = np.zeros(iN, dtype=np.bool_)
    iCalls = 0

    def fakeBoundary(arrIn, nR=128, project=True):
        nonlocal iCalls
        iCalls += 1
        raise RuntimeError("Photon-orbit batch root solve failed for row(s) [1].")

    monkeypatch.setattr(dg, "shadowBoundaryBatch", fakeBoundary)
    with pytest.raises(RuntimeError, match=r"\[1\]"):
        _computeBoundaries(arrParams, arrIsNear, iNR, _makeRngs(6)[0])
    assert iCalls == 10


def testGenerateDatasetStoresResampledParamsAfterRetry(
    tmp_path: Path, monkeypatch
) -> None:
    iN = 10
    iNR = 4
    objReal = dg.shadowBoundaryBatch
    lstSeen: list[np.ndarray] = []
    lstSuccess: list[np.ndarray] = []

    def flakyBoundary(arrIn, nR=128, project=True):
        lstSeen.append(np.array(arrIn, copy=True))
        if len(lstSeen) == 1:
            raise RuntimeError(
                "Photon-orbit batch root solve failed for row(s) [0]."
            )
        arrOut = objReal(arrIn, nR, project)
        lstSuccess.append(np.array(arrIn, copy=True))
        return arrOut

    monkeypatch.setattr(dg, "shadowBoundaryBatch", flakyBoundary)
    sDbPath, sNpyPath = generateDataset(
        iN, 0.0, iNR=iNR, iSeed=7, sOutDir=str(tmp_path / "ds")
    )

    arrParamsStored, arrBoundary, _, _ = loadDataset(sDbPath, sNpyPath)
    arrPreRetry = lstSeen[0]
    assert len(lstSuccess) >= 1
    arrUsed = lstSuccess[-1]
    # the retried row's metadata is the parameters that produced its shadow
    np.testing.assert_array_equal(arrParamsStored[0], arrUsed[0])
    assert not np.array_equal(arrParamsStored[0], arrPreRetry[0])
    np.testing.assert_array_equal(arrParamsStored[1:], arrPreRetry[1:])
    np.testing.assert_array_equal(arrBoundary[0], objReal(arrUsed, iNR)[0])


@pytest.mark.parametrize("iN", [0, 1, 9])
def testSplitAssignRaisesForEmptySubsets(iN: int) -> None:
    rng = _makeRngs(0)[2]
    with pytest.raises(ValueError, match="non-empty"):
        splitAssign(iN, rng)


@pytest.mark.parametrize("iN", [100, 13])
def testSplitAssignShapesAndSizes(iN: int) -> None:
    arrSplit = splitAssign(iN, _makeRngs(0)[2])
    assert arrSplit.shape == (iN,)
    assert arrSplit.dtype == np.int64
    assert set(np.unique(arrSplit).tolist()) == {0, 1, 2}
    iTrain = int(np.floor(0.8 * iN))
    iVal = int(np.floor(0.1 * iN))
    iTest = iN - iTrain - iVal
    assert int(np.sum(arrSplit == 0)) == iTrain
    assert int(np.sum(arrSplit == 1)) == iVal
    assert int(np.sum(arrSplit == 2)) == iTest


@pytest.mark.parametrize("iN", [100, 13])
def testSplitAssignPartitionsAllIndices(iN: int) -> None:
    arrSplit = splitAssign(iN, _makeRngs(1)[2])
    setTrain = set(np.flatnonzero(arrSplit == 0).tolist())
    setVal = set(np.flatnonzero(arrSplit == 1).tolist())
    setTest = set(np.flatnonzero(arrSplit == 2).tolist())
    assert not setTrain & setVal
    assert not setTrain & setTest
    assert not setVal & setTest
    assert setTrain | setVal | setTest == set(range(iN))


def testSplitAssignReproducible() -> None:
    arrA = splitAssign(100, _makeRngs(42)[2])
    arrB = splitAssign(100, _makeRngs(42)[2])
    np.testing.assert_array_equal(arrA, arrB)
    arrC = splitAssign(100, _makeRngs(43)[2])
    assert not np.array_equal(arrA, arrC)


@pytest.mark.parametrize("iN", [100, 20])
def testSplitAssignCustomFractions(iN: int) -> None:
    splitFrac = (0.7, 0.15, 0.15)
    arrSplit = splitAssign(iN, _makeRngs(0)[2], splitFrac)
    assert arrSplit.shape == (iN,)
    assert set(np.unique(arrSplit).tolist()) == {0, 1, 2}
    iTrain = int(np.floor(0.7 * iN))
    iVal = int(np.floor(0.15 * iN))
    iTest = iN - iTrain - iVal
    assert int(np.sum(arrSplit == 0)) == iTrain
    assert int(np.sum(arrSplit == 1)) == iVal
    assert int(np.sum(arrSplit == 2)) == iTest


def testSplitAssignRejectsFractionsNotSummingToOne() -> None:
    with pytest.raises(ValueError, match="sum"):
        splitAssign(100, _makeRngs(0)[2], (0.8, 0.1, 0.05))


def testSplitAssignRejectsNegativeFraction() -> None:
    with pytest.raises(ValueError, match="non-negative"):
        splitAssign(100, _makeRngs(0)[2], (0.9, 0.2, -0.1))


def testSplitAssignRejectsWrongFractionCount() -> None:
    with pytest.raises(ValueError, match="3"):
        splitAssign(100, _makeRngs(0)[2], (0.5, 0.5))


def testSplitAssignRejectsTooSmallNForFractions() -> None:
    with pytest.raises(ValueError, match="non-empty"):
        splitAssign(10, _makeRngs(0)[2], (0.9, 0.05, 0.05))


def makeSyntheticDataset(
    iN: int, iNR: int, iSeed: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Valid params, a random boundary of the right shape, and a split."""
    arrParams = makeValidParams(iN, iSeed)
    arrBoundary = np.random.default_rng(iSeed + 100).normal(
        size=(iN, 2 * iNR - 2, 5)
    )
    arrSplit = splitAssign(iN, _makeRngs(iSeed)[2])
    return arrParams, arrBoundary, arrSplit


def testStoreDatasetWritesArtifacts(tmp_path: Path) -> None:
    iN = 12
    iNR = 8
    arrParams, arrBoundary, arrSplit = makeSyntheticDataset(iN, iNR, 5)
    sOutDir = str(tmp_path / "nested" / "dataset")

    sDbPath, sNpyPath = storeDataset(
        sOutDir, arrParams, arrBoundary, arrSplit, 5, 0.1, iNR, 0.05, False
    )

    assert sDbPath == str(Path(sOutDir) / "dataset.db")
    assert sNpyPath == str(Path(sOutDir) / "shadows.npy")
    assert Path(sDbPath).is_file()
    assert Path(sNpyPath).is_file()
    arrLoaded = np.load(sNpyPath)
    assert arrLoaded.dtype == np.float64
    assert arrLoaded.shape == (iN, 2 * iNR - 2, 5)
    np.testing.assert_array_equal(arrLoaded, arrBoundary)


def testStoreDatasetSqliteRows(tmp_path: Path) -> None:
    iN = 12
    iNR = 8
    iSeed = 3
    fSigma = 0.2
    fPNear = 0.1
    arrParams, arrBoundary, arrSplit = makeSyntheticDataset(iN, iNR, iSeed)
    sDbPath, _ = storeDataset(
        str(tmp_path),
        arrParams,
        arrBoundary,
        arrSplit,
        iSeed,
        fSigma,
        iNR,
        fPNear,
        False,
    )

    objConn = sqlite3.connect(sDbPath)
    try:
        iCount = objConn.execute("SELECT COUNT(*) FROM samples").fetchone()[0]
        lstRows = objConn.execute(
            "SELECT id, m, Q, a, l, split, seed, N, sigma, N_r, pNear "
            "FROM samples ORDER BY id"
        ).fetchall()
    finally:
        objConn.close()

    assert iCount == iN
    assert len(lstRows) == iN
    lstLabels = ["train", "val", "test"]
    for iIdx, tupRow in enumerate(lstRows):
        assert tupRow[0] == iIdx
        assert tupRow[5] == lstLabels[arrSplit[iIdx]]
        assert tupRow[6:] == (iSeed, iN, fSigma, iNR, fPNear)
    for iIdx in (0, iN - 1):
        np.testing.assert_array_equal(lstRows[iIdx][1:5], arrParams[iIdx])


def testStoreDatasetRefusesOverwrite(tmp_path: Path) -> None:
    iN = 12
    iNR = 8
    arrParams, arrBoundary, arrSplit = makeSyntheticDataset(iN, iNR, 7)
    sDbPath, sNpyPath = storeDataset(
        str(tmp_path), arrParams, arrBoundary, arrSplit, 7, 0.0, iNR, 0.05, False
    )
    arrBefore = np.load(sNpyPath)

    with pytest.raises(FileExistsError, match="already exists"):
        storeDataset(
            str(tmp_path),
            arrParams,
            arrBoundary,
            arrSplit,
            7,
            0.0,
            iNR,
            0.05,
            False,
        )
    np.testing.assert_array_equal(np.load(sNpyPath), arrBefore)
    assert Path(sDbPath).is_file()

    arrNew = arrBoundary + 1.0
    storeDataset(str(tmp_path), arrParams, arrNew, arrSplit, 7, 0.5, iNR, 0.05, True)
    np.testing.assert_array_equal(np.load(sNpyPath), arrNew)
    objConn = sqlite3.connect(sDbPath)
    try:
        lstSigma = objConn.execute("SELECT sigma FROM samples").fetchall()
    finally:
        objConn.close()
    assert lstSigma == [(0.5,)] * iN


def testLoadDatasetRoundTrip(tmp_path: Path) -> None:
    iN = 12
    iNR = 8
    iSeed = 5
    fSigma = 0.1
    fPNear = 0.05
    arrParams, arrBoundary, arrSplit = makeSyntheticDataset(iN, iNR, iSeed)
    sDbPath, sNpyPath = storeDataset(
        str(tmp_path),
        arrParams,
        arrBoundary,
        arrSplit,
        iSeed,
        fSigma,
        iNR,
        fPNear,
        False,
    )

    arrParamsOut, arrBoundaryOut, arrSplitOut, cfgDict = loadDataset(
        sDbPath, sNpyPath
    )

    np.testing.assert_array_equal(arrParamsOut, arrParams)
    assert arrParamsOut.shape == (iN, 4)
    assert arrParamsOut.dtype == np.float64
    np.testing.assert_array_equal(arrBoundaryOut, np.load(sNpyPath))
    np.testing.assert_array_equal(arrBoundaryOut, arrBoundary)
    assert arrSplitOut.shape == (iN,)
    assert arrSplitOut.dtype == np.int64
    np.testing.assert_array_equal(arrSplitOut, arrSplit)
    assert set(cfgDict) == {"seed", "N", "sigma", "N_r", "pNear"}
    assert cfgDict == {
        "seed": iSeed,
        "N": iN,
        "sigma": fSigma,
        "N_r": iNR,
        "pNear": fPNear,
    }


def testLoadDatasetUsesIdOrder(tmp_path: Path) -> None:
    iN = 12
    iNR = 8
    arrParams, arrBoundary, arrSplit = makeSyntheticDataset(iN, iNR, 8)
    sDbPath, sNpyPath = storeDataset(
        str(tmp_path), arrParams, arrBoundary, arrSplit, 8, 0.0, iNR, 0.05, False
    )

    objConn = sqlite3.connect(sDbPath)
    try:
        objConn.execute("UPDATE samples SET m = m + 100.0 WHERE id = 3")
        objConn.commit()
    finally:
        objConn.close()

    arrParamsOut, _, _, _ = loadDataset(sDbPath, sNpyPath)
    np.testing.assert_array_equal(arrParamsOut[[0, 1, 2]], arrParams[[0, 1, 2]])
    assert arrParamsOut[3, 0] == pytest.approx(arrParams[3, 0] + 100.0)


def testLoadDatasetRejectsMismatchedRowCount(tmp_path: Path) -> None:
    iN = 12
    iNR = 8
    arrParams, arrBoundary, arrSplit = makeSyntheticDataset(iN, iNR, 9)
    sDbPath, sNpyPath = storeDataset(
        str(tmp_path), arrParams, arrBoundary, arrSplit, 9, 0.0, iNR, 0.05, False
    )
    np.save(sNpyPath, arrBoundary[:-1])

    with pytest.raises(ValueError, match="row count"):
        loadDataset(sDbPath, sNpyPath)


def testLoadDatasetRejectsMismatchedPointCount(tmp_path: Path) -> None:
    iN = 12
    iNR = 8
    arrParams, arrBoundary, arrSplit = makeSyntheticDataset(iN, iNR, 10)
    sDbPath, sNpyPath = storeDataset(
        str(tmp_path), arrParams, arrBoundary, arrSplit, 10, 0.0, iNR, 0.05, False
    )
    np.save(sNpyPath, arrBoundary[:, :-1, :])

    with pytest.raises(ValueError, match="points"):
        loadDataset(sDbPath, sNpyPath)


def testValidateConfigAcceptsValidValues() -> None:
    _validateConfig(12, 8, 0.1, 0.05)
    _validateConfig(10, 3, 0.0, 0.0)
    _validateConfig(10, 3, 0.3, 1.0)


@pytest.mark.parametrize(
    ("iN", "iNR", "fSigma", "fPNear", "stMatch"),
    [
        (9, 8, 0.0, 0.05, "at least 10"),
        (12, 2, 0.0, 0.05, "N_r"),
        (12, 8, -0.1, 0.05, "non-negative"),
        (12, 8, 0.0, -0.01, "pNear"),
        (12, 8, 0.0, 1.01, "pNear"),
    ],
)
def testValidateConfigRejectsInvalidValues(
    iN: int, iNR: int, fSigma: float, fPNear: float, stMatch: str
) -> None:
    with pytest.raises(ValueError, match=stMatch):
        _validateConfig(iN, iNR, fSigma, fPNear)


def testGenerateDatasetRejectsInvalidConfigWithoutFiles(tmp_path: Path) -> None:
    sOutDir = str(tmp_path / "out")
    with pytest.raises(ValueError, match="N_r"):
        generateDataset(12, 0.0, iNR=2, sOutDir=sOutDir)
    assert not Path(sOutDir, "dataset.db").exists()
    assert not Path(sOutDir, "shadows.npy").exists()


def testGenerateDatasetRefusesExistingDatasetBeforeSampling(
    tmp_path: Path, monkeypatch
) -> None:
    iN = 12
    iNR = 8
    sOutDir = str(tmp_path / "out")
    sDbPath, sNpyPath = generateDataset(iN, 0.0, iNR=iNR, iSeed=3, sOutDir=sOutDir)
    bytesDb = Path(sDbPath).read_bytes()
    bytesNpy = Path(sNpyPath).read_bytes()

    def failSampler(*args, **kwargs):
        raise AssertionError("sampleParameters must not run before the check")

    monkeypatch.setattr(dg, "sampleParameters", failSampler)
    with pytest.raises(FileExistsError, match="already exists"):
        generateDataset(iN, 0.0, iNR=iNR, iSeed=4, sOutDir=sOutDir)
    assert Path(sDbPath).read_bytes() == bytesDb
    assert Path(sNpyPath).read_bytes() == bytesNpy


def testGenerateDatasetWritesArtifactsWithExpectedShapes(tmp_path: Path) -> None:
    iN = 12
    iNR = 8
    iSeed = 21
    fPNear = 0.05
    sOutDir = str(tmp_path / "dataset")
    sDbPath, sNpyPath = generateDataset(
        iN, 0.0, iNR=iNR, fPNear=fPNear, iSeed=iSeed, sOutDir=sOutDir
    )

    assert sDbPath == str(Path(sOutDir) / "dataset.db")
    assert sNpyPath == str(Path(sOutDir) / "shadows.npy")
    assert Path(sDbPath).is_file()
    assert Path(sNpyPath).is_file()

    arrBoundary = np.load(sNpyPath)
    assert arrBoundary.dtype == np.float64
    assert arrBoundary.shape == (iN, 2 * iNR - 2, 5)

    arrParamsOut, arrBoundaryOut, arrSplitOut, cfgDict = loadDataset(
        sDbPath, sNpyPath
    )
    assert arrParamsOut.shape == (iN, 4)
    np.testing.assert_array_equal(arrBoundaryOut, arrBoundary)
    assert set(arrSplitOut.tolist()) == {0, 1, 2}
    assert cfgDict == {
        "seed": iSeed,
        "N": iN,
        "sigma": 0.0,
        "N_r": iNR,
        "pNear": fPNear,
    }
    validateParametersBatch(arrParamsOut)


def fetchMetadataRows(sDbPath: str) -> list:
    """All per-sample metadata rows in id order."""
    objConn = sqlite3.connect(sDbPath)
    try:
        return objConn.execute(
            "SELECT id, m, Q, a, l, split, seed, N, sigma, N_r, pNear "
            "FROM samples ORDER BY id"
        ).fetchall()
    finally:
        objConn.close()


def testGenerateDatasetReproducibleSameSeed(tmp_path: Path) -> None:
    iN = 12
    iNR = 8
    iSeed = 17
    fSigma = 0.05
    sDbA, sNpyA = generateDataset(
        iN, fSigma, iNR=iNR, iSeed=iSeed, sOutDir=str(tmp_path / "a")
    )
    sDbB, sNpyB = generateDataset(
        iN, fSigma, iNR=iNR, iSeed=iSeed, sOutDir=str(tmp_path / "b")
    )

    # Bit-identical bulk arrays and row-identical metadata for the same seed.
    assert Path(sNpyA).read_bytes() == Path(sNpyB).read_bytes()
    assert fetchMetadataRows(sDbA) == fetchMetadataRows(sDbB)


def testGenerateDatasetNoiselessVerbatim(tmp_path: Path) -> None:
    iN = 12
    iNR = 8
    iSeed = 11
    sDbPath, sNpyPath = generateDataset(
        iN, 0.0, iNR=iNR, iSeed=iSeed, sOutDir=str(tmp_path / "dataset")
    )

    arrParams, arrBoundary, _, _ = loadDataset(sDbPath, sNpyPath)
    arrExpected = shadowBoundaryBatch(arrParams, iNR)
    np.testing.assert_array_equal(arrBoundary, arrExpected)


def testGenerateDatasetSingleBatchedCall(tmp_path: Path, monkeypatch) -> None:
    iN = 12
    iNR = 8
    lstCalls: list[tuple[int, bool]] = []
    objReal = dg.shadowBoundaryBatch

    def countingBoundary(arrIn, nR=128, project=True):
        lstCalls.append((int(arrIn.shape[0]), project))
        return objReal(arrIn, nR, project)

    monkeypatch.setattr(dg, "shadowBoundaryBatch", countingBoundary)
    generateDataset(iN, 0.0, iNR=iNR, iSeed=5, sOutDir=str(tmp_path / "ds"))

    # One project=False batch of all N rows for a successful run.
    assert lstCalls == [(iN, False)]


def testGenerateDatasetCustomSplitFractions(tmp_path: Path) -> None:
    iN = 20
    iNR = 4
    splitFrac = (0.7, 0.15, 0.15)
    sDbPath, sNpyPath = generateDataset(
        iN, 0.0, iNR=iNR, splitFrac=splitFrac, iSeed=3, sOutDir=str(tmp_path / "ds")
    )

    _, _, arrSplit, _ = loadDataset(sDbPath, sNpyPath)
    iTrain = int(np.floor(0.7 * iN))
    iVal = int(np.floor(0.15 * iN))
    iTest = iN - iTrain - iVal
    assert int(np.sum(arrSplit == 0)) == iTrain
    assert int(np.sum(arrSplit == 1)) == iVal
    assert int(np.sum(arrSplit == 2)) == iTest


def testGenerateDatasetRejectsInvalidSplitFractionsBeforeSampling(
    tmp_path: Path,
) -> None:
    sOutDir = str(tmp_path / "out")
    with pytest.raises(ValueError, match="sum"):
        generateDataset(20, 0.0, iNR=4, splitFrac=(0.8, 0.1, 0.05), sOutDir=sOutDir)
    assert not Path(sOutDir, "dataset.db").exists()
    assert not Path(sOutDir, "shadows.npy").exists()
