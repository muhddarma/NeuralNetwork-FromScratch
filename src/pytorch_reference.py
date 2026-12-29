import numpy as np
import torch
import torch.nn as nn


class TorchReference(nn.Module):

    def __init__(self, architecture):

        super().__init__()

        self.architecture = list(architecture)

        self.layers = nn.ModuleList([
            nn.Linear(
                fan_in,
                fan_out,
                dtype=torch.float64
            )

            for fan_in, fan_out in zip(
                architecture[:-1],
                architecture[1:]
            )
        ])


    def forward(self, X):

        for index, layer in enumerate(self.layers):

            X = layer(X)

            if index < len(self.layers) - 1:

                X = torch.relu(X)

        return X


def transfer_numpy_parameters(
    numpy_model,
    torch_model
):

    parameters = dict(
        numpy_model.named_parameters()
    )

    with torch.no_grad():

        for index, layer in enumerate(
            torch_model.layers
        ):

            layer.weight.copy_(
                torch.from_numpy(
                    parameters[f"W{index}"].T.copy()
                )
            )

            layer.bias.copy_(
                torch.from_numpy(
                    parameters[f"b{index}"].reshape(-1)
                )
            )

    return torch_model


def extract_torch_parameters(model):

    result = {}

    for index, layer in enumerate(model.layers):

        result[f"W{index}"] = (
            layer.weight.detach().cpu()
            .numpy().T.copy()
        )

        result[f"b{index}"] = (
            layer.bias.detach().cpu()
            .numpy().reshape(1, -1).copy()
        )

    return result


def extract_torch_gradients(model):

    result = {}

    for index, layer in enumerate(model.layers):

        result[f"W{index}"] = (
            layer.weight.grad.detach().cpu()
            .numpy().T.copy()
        )

        result[f"b{index}"] = (
            layer.bias.grad.detach().cpu()
            .numpy().reshape(1, -1).copy()
        )

    return result


def compare_arrays(
    first,
    second,
    atol=1e-9,
    rtol=1e-7
):

    first = np.asarray(first)
    second = np.asarray(second)

    if first.shape != second.shape:

        raise ValueError("Array shape mismatch.")

    difference = np.abs(first - second)

    return {
        "maximum_absolute_error": float(
            difference.max()
        ),
        "mean_absolute_error": float(
            difference.mean()
        ),
        "passed": bool(
            np.allclose(
                first,
                second,
                atol=atol,
                rtol=rtol
            )
        )
    }
