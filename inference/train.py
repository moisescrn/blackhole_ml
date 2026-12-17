import json
import os
from copy import deepcopy
from numbers import Integral

import numpy as np
import torch
import torch.nn.functional as F
from numpy.typing import NDArray
from torch.utils.data import DataLoader, TensorDataset

from inference.model import ACTIVATIONS, buildModel
from knn_shadow.data_generation import loadDataset


def flattenXY(arrBoundary: NDArray[np.float64]) -> NDArray[np.float64]:
    """Flatten the plane curve (x, y) point-interleaved to (N, 2M)."""
    return arrBoundary[:, :, :2].reshape(arrBoundary.shape[0], -1)


def computeTargets(arrParams: NDArray[np.float64]) -> NDArray[np.float64]:
    """Fold (m, Q, a, l) into the ratios (|Q/m|, a/m, |l/m|)."""
    m = arrParams[:, 0]
    return np.stack(
        [
            np.abs(arrParams[:, 1] / m),
            arrParams[:, 2] / m,
            np.abs(arrParams[:, 3] / m),
        ],
        axis=1,
    )


def fitNormalization(
    arrTargets: NDArray[np.float64], arrSplit: NDArray[np.int64]
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Per-parameter mean/std of the targets over the train split only."""
    arrTrain = arrTargets[arrSplit == 0]
    arrMean = arrTrain.mean(axis=0)
    arrStd = arrTrain.std(axis=0, ddof=0)
    arrSpread = arrTrain.max(axis=0) - arrTrain.min(axis=0)
    # A constant column can round to a tiny nonzero std, so reject zero spread too.
    if np.any(arrStd == 0.0) or np.any(arrSpread == 0.0):
        raise ValueError("train-split target has zero std; cannot normalize")
    return arrMean, arrStd


def applyNormalization(
    arrTargets: NDArray[np.float64],
    arrMean: NDArray[np.float64],
    arrStd: NDArray[np.float64],
) -> NDArray[np.float64]:
    """Z-score the targets per parameter: z = (t - mean) / std."""
    return (arrTargets - arrMean) / arrStd


def invertNormalization(
    arrNorm: NDArray[np.float64],
    arrMean: NDArray[np.float64],
    arrStd: NDArray[np.float64],
) -> NDArray[np.float64]:
    """Undo the z-score per parameter: t = z * std + mean."""
    return arrNorm * arrStd + arrMean


def trainModel(
    model: torch.nn.Module,
    arrXTrain: NDArray[np.float64],
    arrYTrain: NDArray[np.float64],
    arrXVal: NDArray[np.float64],
    arrYVal: NDArray[np.float64],
    iEpochs: int,
    iBatchSize: int,
    fLr: float,
    iPatience: int,
    fMinDelta: float,
    iSeed: int,
) -> dict:
    """Train with Adam/MSE on batched tensors and early-stop on val loss."""
    if iEpochs < 1 or iPatience < 1:
        raise ValueError("epochs and patience must be positive integers")
    torch.manual_seed(iSeed)
    optimizer = torch.optim.Adam(model.parameters(), lr=fLr)
    generator = torch.Generator().manual_seed(iSeed)
    trainLoader = DataLoader(
        TensorDataset(
            torch.tensor(arrXTrain, dtype=torch.float32),
            torch.tensor(arrYTrain, dtype=torch.float32),
        ),
        batch_size=iBatchSize,
        shuffle=True,
        generator=generator,
    )
    valX = torch.tensor(arrXVal, dtype=torch.float32)
    valY = torch.tensor(arrYVal, dtype=torch.float32)
    best = float("inf")
    bestState = deepcopy(model.state_dict())
    epochsSinceBest = 0
    trainLossHist: list[float] = []
    valLossHist: list[float] = []
    for _ in range(iEpochs):
        model.train()
        runLoss = 0.0
        nSamples = 0
        for xb, yb in trainLoader:
            optimizer.zero_grad()
            pred = model(xb)
            loss = F.mse_loss(pred, yb, reduction="mean")
            loss.backward()
            optimizer.step()
            runLoss += float(loss.item()) * len(xb)
            nSamples += len(xb)
        trainLoss = runLoss / nSamples
        model.eval()
        with torch.no_grad():
            valPred = model(valX)
            valLoss = float(F.mse_loss(valPred, valY, reduction="mean").item())
        trainLossHist.append(trainLoss)
        valLossHist.append(valLoss)
        if valLoss < best - fMinDelta:
            best = valLoss
            bestState = deepcopy(model.state_dict())
            epochsSinceBest = 0
        else:
            epochsSinceBest += 1
        if epochsSinceBest >= iPatience:
            break
    model.load_state_dict(bestState)
    return {
        "trainLoss": trainLossHist,
        "valLoss": valLossHist,
        "bestEpoch": int(np.argmin(valLossHist)) + 1,
        "bestValLoss": best,
        "bestState": bestState,
    }


def evaluate(
    model: torch.nn.Module,
    arrX: NDArray[np.float64],
    arrYFolded: NDArray[np.float64],
    arrMean: NDArray[np.float64],
    arrStd: NDArray[np.float64],
) -> dict[str, NDArray[np.float64]]:
    """Per-parameter MAE and RMSE on de-normalized folded targets, ratio units."""
    model.eval()
    with torch.no_grad():
        objX = torch.tensor(arrX, dtype=torch.float32)
        arrPredNorm = model(objX).numpy()
    arrPred = invertNormalization(arrPredNorm, arrMean, arrStd)
    arrErr = arrPred - arrYFolded
    arrMae = np.mean(np.abs(arrErr), axis=0)
    arrRmse = np.sqrt(np.mean(arrErr**2, axis=0))
    return {"mae": arrMae, "rmse": arrRmse}


def writeResults(
    sRunDir: str,
    sRunId: str,
    dictReport: dict,
    objState: dict,
    bOverwrite: bool,
) -> None:
    """Write one run's JSON report and saved model weights."""
    os.makedirs(sRunDir, exist_ok=True)
    sJsonPath = os.path.join(sRunDir, f"{sRunId}.json")
    with open(sJsonPath, "w", encoding="utf-8") as objFile:
        objFile.write(json.dumps(dictReport, indent=2, allow_nan=False))
    torch.save(objState, os.path.join(sRunDir, f"{sRunId}.pt"))


def _isPositiveInt(objValue: object) -> bool:
    """True only for a strictly positive integer (bool excluded)."""
    if not isinstance(objValue, Integral) or isinstance(objValue, bool):
        return False
    return bool(objValue > 0)


def _validateConfig(config: dict) -> None:
    """Validate caller-supplied configuration values before any work."""
    for sKey in ("epochs", "patience", "batchSize"):
        if not _isPositiveInt(config[sKey]):
            raise ValueError(f"{sKey} must be a positive integer")
    if float(config["lr"]) <= 0.0:
        raise ValueError("lr must be positive")
    if float(config.get("minDelta", 0.0)) < 0.0:
        raise ValueError("minDelta must be non-negative")
    sActivation = config["activation"]
    if sActivation not in ACTIVATIONS:
        raise ValueError(
            f"unknown activation '{sActivation}'; expected one of "
            f"{sorted(ACTIVATIONS)}"
        )
    sKind = config.get("kind", "mlp")
    if sKind not in ("mlp", "cnn"):
        raise ValueError(f"unknown model kind '{sKind}'; expected 'mlp' or 'cnn'")
    for objSize in config.get("hiddenSizes", []):
        if not _isPositiveInt(objSize):
            raise ValueError("hiddenSizes entries must be positive integers")


def trainEstimator(
    config: dict,
    run_id: str,
    out_dir: str,
    overwrite: bool,
) -> dict:
    """Train one configured estimator and store its per-run artifact."""
    _validateConfig(config)
    sRunDir = os.path.join(out_dir, run_id)
    if os.path.exists(sRunDir) and not overwrite:
        raise FileExistsError(
            f"run '{run_id}' already exists in '{out_dir}'; pass overwrite=True"
        )
    sDbPath = os.path.join(config["datasetDir"], "dataset.db")
    sNpyPath = os.path.join(config["datasetDir"], "shadows.npy")
    arrParams, arrBoundary, arrSplit, cfg = loadDataset(sDbPath, sNpyPath)
    iNR = int(cfg["N_r"])
    iM = 2 * iNR - 2
    iInputDim = 2 * iM
    arrX = flattenXY(arrBoundary)
    arrY = computeTargets(arrParams)
    arrMean, arrStd = fitNormalization(arrY, arrSplit)
    arrYNorm = applyNormalization(arrY, arrMean, arrStd)
    maskTrain = arrSplit == 0
    maskVal = arrSplit == 1
    maskTest = arrSplit == 2
    iSeed = int(config["seed"])
    torch.manual_seed(iSeed)
    model = buildModel(config, iInputDim)
    res = trainModel(
        model,
        arrX[maskTrain],
        arrYNorm[maskTrain],
        arrX[maskVal],
        arrYNorm[maskVal],
        int(config["epochs"]),
        int(config["batchSize"]),
        float(config["lr"]),
        int(config["patience"]),
        float(config.get("minDelta", 0.0)),
        iSeed,
    )
    valMetrics = evaluate(model, arrX[maskVal], arrY[maskVal], arrMean, arrStd)
    testMetrics = evaluate(model, arrX[maskTest], arrY[maskTest], arrMean, arrStd)
    dictReport = {
        "runId": run_id,
        "config": {
            "datasetDir": config["datasetDir"],
            "hiddenSizes": list(config["hiddenSizes"]),
            "activation": config["activation"],
            "kind": config.get("kind", "mlp"),
            "batchSize": int(config["batchSize"]),
            "epochs": int(config["epochs"]),
            "lr": float(config["lr"]),
            "optimizer": "adam",
            "loss": "mse",
            "lossReduction": "mean",
            "seed": iSeed,
            "patience": int(config["patience"]),
            "minDelta": float(config.get("minDelta", 0.0)),
            "inputDim": iInputDim,
        },
        "dataset": {
            "dir": config["datasetDir"],
            "seed": int(cfg["seed"]),
            "N": int(cfg["N"]),
            "N_r": iNR,
            "sigma": float(cfg["sigma"]),
            "pNear": float(cfg["pNear"]),
        },
        "normalization": {
            "targets": ["|Q/m|", "a/m", "|l/m|"],
            "mean": arrMean.tolist(),
            "std": arrStd.tolist(),
        },
        "results": {
            "lossHistory": {
                "train": res["trainLoss"],
                "val": res["valLoss"],
            },
            "bestEpoch": res["bestEpoch"],
            "bestValLoss": float(res["bestValLoss"]),
            "finalLoss": float(res["bestValLoss"]),
            "val": {
                "mae": valMetrics["mae"].tolist(),
                "rmse": valMetrics["rmse"].tolist(),
            },
            "test": {
                "mae": testMetrics["mae"].tolist(),
                "rmse": testMetrics["rmse"].tolist(),
            },
        },
    }
    writeResults(sRunDir, run_id, dictReport, model.state_dict(), overwrite)
    return dictReport
