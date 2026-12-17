import json
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
from numpy.typing import NDArray
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from inference.model import NeuralEstimator  # noqa: E402
from inference.train import (  # noqa: E402
    applyNormalization,
    computeTargets,
    evaluate,
    fitNormalization,
    flattenXY,
    invertNormalization,
    trainEstimator,
    trainModel,
)
from knn_shadow.data_generation import generateDataset, loadDataset  # noqa: E402


def _boundaryWithSentinels(
    iN: int = 3, iM: int = 4, fAngleSentinel: float = 999.0
) -> NDArray[np.float64]:
    """Synthetic (N, M, 5) boundary with distinct (x, y) and sentinels."""
    arr = np.zeros((iN, iM, 5))
    arr[:, :, 0] = np.arange(iN * iM).reshape(iN, iM)
    arr[:, :, 1] = -np.arange(iN * iM).reshape(iN, iM) - 0.5
    arr[:, :, 2:] = np.array([fAngleSentinel, -fAngleSentinel, 7.0])
    return arr


def testFlattenXYInterleavesEachPoint() -> None:
    arrBoundary = _boundaryWithSentinels()

    arrFlat = flattenXY(arrBoundary)

    assert arrFlat.shape == (3, 8)
    assert arrFlat[0].tolist() == pytest.approx(
        [0.0, -0.5, 1.0, -1.5, 2.0, -2.5, 3.0, -3.5]
    )


def testFlattenXYIgnoresThetaPsiRpColumns() -> None:
    arrBase = _boundaryWithSentinels(fAngleSentinel=999.0)
    arrOther = _boundaryWithSentinels(fAngleSentinel=-1.0)
    arrOther[:, :, 4] = 1234.0

    arrBaseFlat = flattenXY(arrBase)
    arrOtherFlat = flattenXY(arrOther)

    assert np.array_equal(arrBaseFlat, arrOtherFlat)


def testComputeTargetsFoldsQAndLAndKeepsASigned() -> None:
    arrParams = np.array(
        [
            [2.0, 0.4, 0.8, -0.6],
            [2.0, -0.4, -0.8, 0.6],
        ]
    )

    arrTargets = computeTargets(arrParams)

    assert arrTargets.shape == (2, 3)
    assert arrTargets[0].tolist() == pytest.approx([0.2, 0.4, 0.3])
    assert arrTargets[1].tolist() == pytest.approx([0.2, -0.4, 0.3])


def _targetsAndSplit() -> tuple[NDArray[np.float64], NDArray[np.int64]]:
    """Synthetic (6, 3) targets with 3 train, 1 val and 2 test rows."""
    arrTargets = np.array(
        [
            [0.2, 0.4, 0.3],
            [0.4, -0.2, 0.9],
            [0.6, 0.1, 0.6],
            [0.3, 0.5, 0.2],
            [0.25, -0.4, 0.8],
            [0.5, 0.0, 0.4],
        ]
    )
    arrSplit = np.array([0, 0, 0, 1, 2, 2], dtype=np.int64)
    return arrTargets, arrSplit


def testFitNormalizationIgnoresNonTrainRows() -> None:
    arrTargets, arrSplit = _targetsAndSplit()
    arrMean, arrStd = fitNormalization(arrTargets, arrSplit)

    arrLeaked = arrTargets.copy()
    arrLeaked[arrSplit != 0] = 1.0e9
    arrMeanLeaked, arrStdLeaked = fitNormalization(arrLeaked, arrSplit)

    assert np.array_equal(arrMean, arrMeanLeaked)
    assert np.array_equal(arrStd, arrStdLeaked)


def testFitNormalizationUsesTrainRowsPopulationStd() -> None:
    arrTargets, arrSplit = _targetsAndSplit()
    arrTrain = arrTargets[arrSplit == 0]

    arrMean, arrStd = fitNormalization(arrTargets, arrSplit)

    assert arrMean.shape == (3,)
    assert arrStd.shape == (3,)
    assert arrMean.tolist() == pytest.approx(arrTrain.mean(axis=0).tolist())
    assert arrStd.tolist() == pytest.approx(arrTrain.std(axis=0, ddof=0).tolist())


def testApplyNormalizationZeroMeanUnitStdOnTrainSplit() -> None:
    arrTargets, arrSplit = _targetsAndSplit()
    arrMean, arrStd = fitNormalization(arrTargets, arrSplit)

    arrNorm = applyNormalization(arrTargets, arrMean, arrStd)
    arrNormTrain = arrNorm[arrSplit == 0]

    assert np.array_equal(arrNorm, (arrTargets - arrMean) / arrStd)
    assert arrNormTrain.mean(axis=0).tolist() == pytest.approx(
        [0.0, 0.0, 0.0], abs=1e-12
    )
    assert arrNormTrain.std(axis=0, ddof=0).tolist() == pytest.approx(
        [1.0, 1.0, 1.0]
    )


def testInvertNormalizationRoundTripsApply() -> None:
    arrTargets, arrSplit = _targetsAndSplit()
    arrMean, arrStd = fitNormalization(arrTargets, arrSplit)

    arrRoundTrip = invertNormalization(
        applyNormalization(arrTargets, arrMean, arrStd), arrMean, arrStd
    )

    assert arrRoundTrip == pytest.approx(arrTargets)


def testFitNormalizationRaisesOnConstantTrainTarget() -> None:
    arrTargets, arrSplit = _targetsAndSplit()
    arrTargets[arrSplit == 0, 1] = 0.7

    with pytest.raises(ValueError):
        fitNormalization(arrTargets, arrSplit)


def _constantModel() -> nn.Module:
    """Model whose output is a single learnable 3-vector."""

    class ConstantModel(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.pred = nn.Parameter(torch.zeros(3))

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.pred.unsqueeze(0).expand(x.shape[0], -1)

    return ConstantModel()


def _constantData(
    iN: int = 4, fTarget: float = 5.0
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Fixed dataset with neutral inputs and a constant target."""
    arrX = np.zeros((iN, 2))
    arrY = np.full((iN, 3), fTarget)
    return arrX, arrY


def testTrainModelRecordsOneLossEntryPerEpoch() -> None:
    rng = np.random.default_rng(0)
    arrXTrain = rng.normal(size=(8, 8))
    arrYTrain = rng.normal(size=(8, 3))
    arrXVal = rng.normal(size=(4, 8))
    arrYVal = rng.normal(size=(4, 3))
    model = NeuralEstimator(8, [8], "relu")

    res = trainModel(
        model,
        arrXTrain,
        arrYTrain,
        arrXVal,
        arrYVal,
        iEpochs=4,
        iBatchSize=2,
        fLr=1e-3,
        iPatience=100,
        fMinDelta=0.0,
        iSeed=0,
    )

    assert len(res["trainLoss"]) == 4
    assert len(res["valLoss"]) == 4
    assert all(np.isfinite(res["trainLoss"]))
    assert all(np.isfinite(res["valLoss"]))


def testTrainModelRestoresBestStateWeights() -> None:
    rng = np.random.default_rng(1)
    arrXTrain = rng.normal(size=(8, 8))
    arrYTrain = rng.normal(size=(8, 3))
    arrXVal = rng.normal(size=(4, 8))
    arrYVal = rng.normal(size=(4, 3))
    model = NeuralEstimator(8, [8], "relu")

    res = trainModel(
        model,
        arrXTrain,
        arrYTrain,
        arrXVal,
        arrYVal,
        iEpochs=5,
        iBatchSize=2,
        fLr=1e-2,
        iPatience=2,
        fMinDelta=0.0,
        iSeed=0,
    )

    for sKey, tVal in model.state_dict().items():
        assert torch.equal(tVal, res["bestState"][sKey])


def testTrainModelStopsEarlyOnPlateau() -> None:
    arrX, arrY = _constantData()
    model = _constantModel()

    res = trainModel(
        model,
        arrX,
        arrY,
        arrX,
        arrY,
        iEpochs=20,
        iBatchSize=4,
        fLr=0.0,
        iPatience=2,
        fMinDelta=0.0,
        iSeed=0,
    )

    assert len(res["valLoss"]) == 3
    assert len(res["valLoss"]) < 20
    assert res["bestEpoch"] == int(np.argmin(res["valLoss"])) + 1


def testTrainModelMinDeltaTreatsTinyDropAsNonImproving() -> None:
    arrX, arrY = _constantData()

    modelZero = _constantModel()
    resZero = trainModel(
        modelZero,
        arrX,
        arrY,
        arrX,
        arrY,
        iEpochs=10,
        iBatchSize=4,
        fLr=0.1,
        iPatience=2,
        fMinDelta=0.0,
        iSeed=0,
    )

    modelBig = _constantModel()
    resBig = trainModel(
        modelBig,
        arrX,
        arrY,
        arrX,
        arrY,
        iEpochs=10,
        iBatchSize=4,
        fLr=0.1,
        iPatience=2,
        fMinDelta=100.0,
        iSeed=0,
    )

    assert len(resZero["valLoss"]) == 10
    assert len(resBig["valLoss"]) < len(resZero["valLoss"])
    # Sub-minDelta drops are not improvements, so only epoch 1 weights remain.
    assert float(modelBig.pred[0].detach()) < 0.2
    assert float(modelZero.pred[0].detach()) > 0.5


class _ConstantOutputModel(nn.Module):
    """Model whose forward returns the same normalized 3-vector for every row."""

    def __init__(self, arrPredNorm: NDArray[np.float64]) -> None:
        super().__init__()
        self.register_buffer("pred", torch.tensor(arrPredNorm, dtype=torch.float32))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.pred.unsqueeze(0).expand(x.shape[0], -1)


def _manualMetrics(
    arrPredNorm: NDArray[np.float64],
    arrYFolded: NDArray[np.float64],
    arrMean: NDArray[np.float64],
    arrStd: NDArray[np.float64],
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Hand-computed per-parameter MAE and RMSE in ratio units."""
    arrPred = invertNormalization(
        np.broadcast_to(arrPredNorm, arrYFolded.shape), arrMean, arrStd
    )
    arrErr = arrPred - arrYFolded
    arrMae = np.mean(np.abs(arrErr), axis=0)
    arrRmse = np.sqrt(np.mean(arrErr**2, axis=0))
    return arrMae, arrRmse


def testEvaluateReturnsPerParamMaeAndRmseInRatioUnits() -> None:
    arrPredNorm = np.array([1.0, -1.0, 0.5])
    arrMean = np.array([0.3, 0.1, 0.4])
    arrStd = np.array([0.2, 0.5, 1.0])
    arrYFolded = np.array([[0.4, -0.2, 0.7], [0.7, -0.7, 1.4]])
    arrX = np.zeros((2, 4))
    model = _ConstantOutputModel(arrPredNorm)

    res = evaluate(model, arrX, arrYFolded, arrMean, arrStd)

    arrMae, arrRmse = _manualMetrics(arrPredNorm, arrYFolded, arrMean, arrStd)
    assert set(res.keys()) == {"mae", "rmse"}
    assert res["mae"].shape == (3,)
    assert res["rmse"].shape == (3,)
    assert res["mae"].tolist() == pytest.approx(arrMae.tolist())
    assert res["rmse"].tolist() == pytest.approx(arrRmse.tolist())
    # Distinct MAE and RMSE guard against mixing the two formulas.
    assert res["mae"].tolist() == pytest.approx([0.15, 0.25, 0.35])
    assert res["rmse"].tolist() == pytest.approx(
        [np.sqrt(0.025), np.sqrt(0.065), np.sqrt(0.145)]
    )


def testEvaluateMaeDiffersFromRmseOnAsymmetricErrors() -> None:
    arrPredNorm = np.zeros(3)
    arrMean = np.zeros(3)
    arrStd = np.ones(3)
    arrYFolded = np.array([[0.0, 0.0, 0.0], [1.0, 2.0, 3.0]])
    arrX = np.zeros((2, 2))
    model = _ConstantOutputModel(arrPredNorm)

    res = evaluate(model, arrX, arrYFolded, arrMean, arrStd)

    assert res["mae"].tolist() == pytest.approx([0.5, 1.0, 1.5])
    assert res["rmse"].tolist() == pytest.approx(
        [np.sqrt(0.5), np.sqrt(2.0), np.sqrt(4.5)]
    )


def testTrainModelRaisesOnNonPositiveEpochsOrPatience() -> None:
    arrX, arrY = _constantData()
    model = _constantModel()

    with pytest.raises(ValueError):
        trainModel(
            model,
            arrX,
            arrY,
            arrX,
            arrY,
            iEpochs=0,
            iBatchSize=4,
            fLr=0.1,
            iPatience=2,
            fMinDelta=0.0,
            iSeed=0,
        )
    with pytest.raises(ValueError):
        trainModel(
            model,
            arrX,
            arrY,
            arrX,
            arrY,
            iEpochs=2,
            iBatchSize=4,
            fLr=0.1,
            iPatience=0,
            fMinDelta=0.0,
            iSeed=0,
        )


def _tinyDatasetConfig(objTmpPath: Path, sName: str = "ds") -> dict:
    """Generate a tiny dataset and return a matching estimator config."""
    sDatasetDir = str(objTmpPath / sName)
    generateDataset(
        iN=20,
        fSigma=0.1,
        iNR=16,
        fPNear=0.0,
        splitFrac=(0.6, 0.2, 0.2),
        iSeed=7,
        sOutDir=sDatasetDir,
    )
    return {
        "datasetDir": sDatasetDir,
        "hiddenSizes": [16],
        "activation": "relu",
        "batchSize": 8,
        "epochs": 2,
        "lr": 1e-3,
        "patience": 2,
        "seed": 0,
    }


def testTrainEstimatorWritesArtifactsAndReport(tmp_path: Path) -> None:
    config = _tinyDatasetConfig(tmp_path)
    sOutDir = str(tmp_path / "out")

    dictReport = trainEstimator(config, "runA", sOutDir, False)

    objJsonPath = tmp_path / "out" / "runA" / "runA.json"
    objPtPath = tmp_path / "out" / "runA" / "runA.pt"
    assert objJsonPath.exists()
    assert objPtPath.exists()
    with open(objJsonPath, encoding="utf-8") as objFile:
        dictLoaded = json.load(objFile)

    assert dictLoaded["runId"] == "runA"
    assert dictReport["runId"] == "runA"

    dictCfg = dictLoaded["config"]
    assert dictCfg["hiddenSizes"] == [16]
    assert dictCfg["activation"] == "relu"
    assert dictCfg["batchSize"] == 8
    assert dictCfg["epochs"] == 2
    assert dictCfg["lr"] == pytest.approx(1e-3)
    assert dictCfg["optimizer"] == "adam"
    assert dictCfg["seed"] == 0
    assert dictCfg["patience"] == 2
    assert dictCfg["minDelta"] == pytest.approx(0.0)
    assert dictCfg["inputDim"] == 2 * (2 * 16 - 2)
    assert dictCfg["datasetDir"] == config["datasetDir"]

    dictData = dictLoaded["dataset"]
    assert dictData["dir"] == config["datasetDir"]
    assert dictData["seed"] == 7
    assert dictData["N"] == 20
    assert dictData["N_r"] == 16
    assert dictData["sigma"] == pytest.approx(0.1)
    assert dictData["pNear"] == pytest.approx(0.0)

    dictNorm = dictLoaded["normalization"]
    assert dictNorm["targets"] == ["|Q/m|", "a/m", "|l/m|"]
    assert len(dictNorm["mean"]) == 3
    assert len(dictNorm["std"]) == 3

    dictRes = dictLoaded["results"]
    dictHist = dictRes["lossHistory"]
    assert len(dictHist["train"]) == len(dictHist["val"])
    assert len(dictHist["train"]) >= 1
    assert isinstance(dictRes["bestEpoch"], int)
    assert np.isfinite(dictRes["finalLoss"])
    for sSplit in ("val", "test"):
        assert len(dictRes[sSplit]["mae"]) == 3
        assert len(dictRes[sSplit]["rmse"]) == 3
        assert all(np.isfinite(dictRes[sSplit]["mae"]))
        assert all(np.isfinite(dictRes[sSplit]["rmse"]))

    objState = torch.load(objPtPath, weights_only=True)
    assert isinstance(objState, dict)
    assert len(objState) > 0


def testTrainEstimatorRefusesOverwriteUnlessFlagged(tmp_path: Path) -> None:
    config = _tinyDatasetConfig(tmp_path)
    sOutDir = str(tmp_path / "out")
    trainEstimator(config, "runA", sOutDir, False)

    with pytest.raises(FileExistsError):
        trainEstimator(config, "runA", sOutDir, False)

    dictReport = trainEstimator(config, "runA", sOutDir, True)
    assert dictReport["runId"] == "runA"
    assert (tmp_path / "out" / "runA" / "runA.json").exists()
    assert (tmp_path / "out" / "runA" / "runA.pt").exists()


def testTrainEstimatorIsDeterministicForSameSeed(tmp_path: Path) -> None:
    config = _tinyDatasetConfig(tmp_path)
    sOutDir = str(tmp_path / "out")

    dictA = trainEstimator(config, "detA", sOutDir, False)
    dictB = trainEstimator(config, "detB", sOutDir, False)

    resA = dictA["results"]
    resB = dictB["results"]
    assert resA["finalLoss"] == pytest.approx(resB["finalLoss"], rel=0, abs=1e-12)
    for sSplit in ("val", "test"):
        for sMetric in ("mae", "rmse"):
            assert resA[sSplit][sMetric] == pytest.approx(
                resB[sSplit][sMetric], rel=0, abs=1e-9
            )

    objStateA = torch.load(tmp_path / "out" / "detA" / "detA.pt", weights_only=True)
    objStateB = torch.load(tmp_path / "out" / "detB" / "detB.pt", weights_only=True)
    assert objStateA.keys() == objStateB.keys()
    for sKey, tA in objStateA.items():
        assert torch.allclose(tA, objStateB[sKey], rtol=0, atol=1e-9)


def testTrainEstimatorDifferentSeedDiffers(tmp_path: Path) -> None:
    config = _tinyDatasetConfig(tmp_path)
    sOutDir = str(tmp_path / "out")
    dictConfigOther = {**config, "seed": 123}

    dictA = trainEstimator(config, "seedA", sOutDir, False)
    dictB = trainEstimator(dictConfigOther, "seedB", sOutDir, False)

    objStateA = torch.load(
        tmp_path / "out" / "seedA" / "seedA.pt", weights_only=True
    )
    objStateB = torch.load(
        tmp_path / "out" / "seedB" / "seedB.pt", weights_only=True
    )
    assert any(
        not torch.allclose(tA, objStateB[sKey], rtol=0, atol=1e-9)
        for sKey, tA in objStateA.items()
    )
    assert dictA["results"]["finalLoss"] != pytest.approx(
        dictB["results"]["finalLoss"], rel=0, abs=1e-12
    )


def testTrainEstimatorEndToEndTinyDataset(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config = _tinyDatasetConfig(tmp_path)
    config.update(
        {
            "hiddenSizes": [16, 16],
            "activation": "relu",
            "batchSize": 8,
            "epochs": 3,
            "lr": 1e-3,
            "patience": 2,
            "seed": 0,
        }
    )
    arrParams, arrBoundary, arrSplit, _ = loadDataset(
        str(tmp_path / "ds" / "dataset.db"),
        str(tmp_path / "ds" / "shadows.npy"),
    )
    arrX = flattenXY(arrBoundary)
    arrY = computeTargets(arrParams)
    maskTrain = arrSplit == 0
    maskVal = arrSplit == 1
    maskTest = arrSplit == 2
    arrMean, arrStd = fitNormalization(arrY, arrSplit)
    dictSeenX: dict[str, NDArray[np.float64]] = {}
    dictSeenY: dict[str, NDArray[np.float64]] = {}
    listEvalRows: list[int] = []
    listEvalX: list[NDArray[np.float64]] = []

    def spyTrainModel(
        model: nn.Module,
        arrXTrain: NDArray[np.float64],
        arrYTrain: NDArray[np.float64],
        arrXVal: NDArray[np.float64],
        arrYVal: NDArray[np.float64],
        *args: object,
        **kwargs: object,
    ) -> dict:
        dictSeenX["train"] = arrXTrain
        dictSeenX["val"] = arrXVal
        dictSeenY["train"] = arrYTrain
        dictSeenY["val"] = arrYVal
        return trainModel(
            model, arrXTrain, arrYTrain, arrXVal, arrYVal, *args, **kwargs
        )

    def spyEvaluate(
        model: nn.Module,
        arrXArg: NDArray[np.float64],
        arrYFolded: NDArray[np.float64],
        arrMeanArg: NDArray[np.float64],
        arrStdArg: NDArray[np.float64],
    ) -> dict:
        listEvalRows.append(int(arrXArg.shape[0]))
        listEvalX.append(arrXArg)
        return evaluate(model, arrXArg, arrYFolded, arrMeanArg, arrStdArg)

    monkeypatch.setattr("inference.train.trainModel", spyTrainModel)
    monkeypatch.setattr("inference.train.evaluate", spyEvaluate)

    dictReport = trainEstimator(config, "e2e", str(tmp_path / "out"), False)

    arrYNorm = applyNormalization(arrY, arrMean, arrStd)
    assert np.array_equal(dictSeenX["train"], arrX[maskTrain])
    assert np.array_equal(dictSeenX["val"], arrX[maskVal])
    assert np.array_equal(dictSeenY["train"], arrYNorm[maskTrain])
    assert np.array_equal(dictSeenY["val"], arrYNorm[maskVal])
    assert listEvalRows == [int(maskVal.sum()), int(maskTest.sum())]
    assert np.array_equal(listEvalX[0], arrX[maskVal])
    assert np.array_equal(listEvalX[1], arrX[maskTest])
    assert dictReport["normalization"]["mean"] == pytest.approx(arrMean.tolist())
    assert dictReport["normalization"]["std"] == pytest.approx(arrStd.tolist())

    dictTest = dictReport["results"]["test"]
    for sMetric in ("mae", "rmse"):
        arrMetric = np.asarray(dictTest[sMetric])
        assert arrMetric.shape == (3,)
        assert np.all(np.isfinite(arrMetric))
    assert 1 <= len(dictReport["results"]["lossHistory"]["train"]) <= 3

    objState = torch.load(tmp_path / "out" / "e2e" / "e2e.pt", weights_only=True)
    assert all(tTensor.device.type == "cpu" for tTensor in objState.values())


@pytest.mark.parametrize(
    ("sField", "objBadValue"),
    [
        ("epochs", 0),
        ("patience", 0),
        ("batchSize", 0),
        ("lr", 0.0),
        ("minDelta", -1.0),
        ("activation", "swish"),
        ("kind", "transformer"),
        ("hiddenSizes", [16, 0]),
    ],
)
def testTrainEstimatorRejectsInvalidConfig(
    tmp_path: Path, sField: str, objBadValue: object
) -> None:
    config: dict = {
        "datasetDir": str(tmp_path / "missingDataset"),
        "hiddenSizes": [16, 16],
        "activation": "relu",
        "batchSize": 8,
        "epochs": 2,
        "lr": 1e-3,
        "patience": 2,
        "seed": 0,
    }
    config[sField] = objBadValue
    sOutDir = str(tmp_path / "out")

    with pytest.raises(ValueError):
        trainEstimator(config, "bad", sOutDir, False)

    assert not (tmp_path / "out").exists()


def testTrainEstimatorInvalidConfigLeavesExistingArtifactUntouched(
    tmp_path: Path,
) -> None:
    config = _tinyDatasetConfig(tmp_path)
    config["epochs"] = 0
    sOutDir = str(tmp_path / "out")
    objRunDir = tmp_path / "out" / "existing"
    objRunDir.mkdir(parents=True)
    objJson = objRunDir / "existing.json"
    objJson.write_text('{"keep": true}', encoding="utf-8")

    with pytest.raises(ValueError):
        trainEstimator(config, "existing", sOutDir, True)

    assert objJson.read_text(encoding="utf-8") == '{"keep": true}'
    assert not (objRunDir / "existing.pt").exists()
