import sys
from pathlib import Path

import pytest
import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from inference.model import (  # noqa: E402
    ACTIVATIONS,
    CNNEstimator,
    NeuralEstimator,
    buildModel,
)


def testActivationsRegistryExposesTheSupportedNames() -> None:
    assert set(ACTIVATIONS) == {"relu", "tanh", "leaky_relu"}
    assert ACTIVATIONS["relu"] is nn.ReLU
    assert ACTIVATIONS["tanh"] is nn.Tanh
    assert ACTIVATIONS["leaky_relu"] is nn.LeakyReLU


def testNeuralEstimatorEmptyHiddenIsASingleLinear() -> None:
    model = NeuralEstimator(10, [], "relu")
    x = torch.zeros((4, 10))

    y = model(x)

    assert y.shape == (4, 3)
    layers = list(model.net)
    assert len(layers) == 1
    assert isinstance(layers[0], nn.Linear)
    assert layers[0].in_features == 10
    assert layers[0].out_features == 3


def testNeuralEstimatorBuildsLinearActivationPerHiddenLayer() -> None:
    model = NeuralEstimator(10, [8, 8], "relu")
    x = torch.zeros((4, 10))

    y = model(x)

    assert y.shape == (4, 3)
    layers = list(model.net)
    # Two hidden (Linear + act) pairs plus the final output Linear
    assert len(layers) == 5
    assert isinstance(layers[0], nn.Linear) and layers[0].out_features == 8
    assert isinstance(layers[1], nn.ReLU)
    assert isinstance(layers[2], nn.Linear) and layers[2].out_features == 8
    assert isinstance(layers[3], nn.ReLU)
    assert isinstance(layers[4], nn.Linear) and layers[4].out_features == 3
    assert not isinstance(layers[-1], (nn.ReLU, nn.Tanh, nn.LeakyReLU))


def testNeuralEstimatorInstantiatesFreshActivationPerLayer() -> None:
    model = NeuralEstimator(10, [8, 8], "tanh")

    layers = list(model.net)
    assert isinstance(layers[1], nn.Tanh)
    assert isinstance(layers[3], nn.Tanh)
    assert layers[1] is not layers[3]


def testNeuralEstimatorRejectsUnknownActivation() -> None:
    with pytest.raises(ValueError):
        NeuralEstimator(10, [8], "nope")


def testCNNEstimatorMapsToThreeOutputs() -> None:
    model = CNNEstimator(10, [], "relu")
    x = torch.zeros((4, 10))

    y = model(x)

    assert y.shape == (4, 3)


def testCNNEstimatorIsAOneDimensionalConvNet() -> None:
    model = CNNEstimator(10, [], "relu")

    assert any(isinstance(m, nn.Conv1d) for m in model.modules())


def testBuildModelDefaultsToTheMlp() -> None:
    config = {"hiddenSizes": [8], "activation": "relu"}

    model = buildModel(config, 10)

    assert isinstance(model, NeuralEstimator)
    assert model(torch.zeros((4, 10))).shape == (4, 3)


def testBuildModelSelectsTheCnnByKind() -> None:
    config = {"hiddenSizes": [8], "activation": "relu", "kind": "cnn"}

    model = buildModel(config, 10)

    assert isinstance(model, CNNEstimator)
    assert model(torch.zeros((4, 10))).shape == (4, 3)


def testBuildModelRejectsUnknownKind() -> None:
    config = {"hiddenSizes": [8], "activation": "relu", "kind": "weird"}

    with pytest.raises(ValueError):
        buildModel(config, 10)


def testBuildModelPropagatesUnknownActivation() -> None:
    config = {"hiddenSizes": [8], "activation": "nope"}

    with pytest.raises(ValueError):
        buildModel(config, 10)
