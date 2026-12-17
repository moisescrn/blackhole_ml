from collections.abc import Sequence

import torch
import torch.nn as nn

ACTIVATIONS: dict[str, type[nn.Module]] = {
    "relu": nn.ReLU,
    "tanh": nn.Tanh,
    "leaky_relu": nn.LeakyReLU,
}


def _resolveActivation(activation: str) -> type[nn.Module]:
    """Look up an activation class by name, raising on unknown names."""
    if activation not in ACTIVATIONS:
        raise ValueError(
            f"unknown activation '{activation}'; expected one of "
            f"{sorted(ACTIVATIONS)}"
        )
    return ACTIVATIONS[activation]


def _buildHead(
    inputDim: int,
    hiddenSizes: Sequence[int],
    activation: str,
    outputDim: int,
) -> nn.Sequential:
    """Build Linear→activation layers per hidden width then a bare output Linear."""
    activationCls = _resolveActivation(activation)
    layers: list[nn.Module] = []
    prevDim = inputDim
    for hiddenDim in hiddenSizes:
        layers.append(nn.Linear(prevDim, hiddenDim))
        layers.append(activationCls())
        prevDim = hiddenDim
    layers.append(nn.Linear(prevDim, outputDim))
    return nn.Sequential(*layers)


class NeuralEstimator(nn.Module):
    """Configurable MLP mapping the flattened shadow curve to the folded ratios."""

    def __init__(
        self,
        inputDim: int,
        hiddenSizes: Sequence[int],
        activation: str,
        outputDim: int = 3,
    ) -> None:
        super().__init__()
        self.net = _buildHead(inputDim, hiddenSizes, activation, outputDim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class CNNEstimator(nn.Module):
    """Small 1D-CNN over the ordered boundary points with the same 3-output head."""

    def __init__(
        self,
        inputDim: int,
        hiddenSizes: Sequence[int],
        activation: str,
        outputDim: int = 3,
    ) -> None:
        super().__init__()
        if inputDim % 2 != 0 or inputDim < 2:
            raise ValueError(
                f"inputDim must be an even positive integer, got {inputDim}"
            )
        activationCls = _resolveActivation(activation)
        self.iPoints = inputDim // 2
        self.conv = nn.Sequential(
            nn.Conv1d(2, 8, kernel_size=5, padding=2),
            activationCls(),
            nn.Conv1d(8, 16, kernel_size=5, padding=2),
            activationCls(),
        )
        self.head = _buildHead(16 * self.iPoints, hiddenSizes, activation, outputDim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xSeq = x.reshape(x.shape[0], self.iPoints, 2).transpose(1, 2)
        return self.head(self.conv(xSeq).flatten(1))


def buildModel(config: dict, inputDim: int) -> nn.Module:
    """Build the network selected by config['kind'] (default 'mlp')."""
    kind = config.get("kind", "mlp")
    hiddenSizes = config["hiddenSizes"]
    activation = config["activation"]
    if kind == "mlp":
        return NeuralEstimator(inputDim, hiddenSizes, activation)
    if kind == "cnn":
        return CNNEstimator(inputDim, hiddenSizes, activation)
    raise ValueError(f"unknown model kind '{kind}'; expected 'mlp' or 'cnn'")
