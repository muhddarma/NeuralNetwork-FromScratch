import numpy as np


def initialize_weights(
    fan_in,
    fan_out,
    method="xavier",
    rng=None
):

    if fan_in <= 0 or fan_out <= 0:

        raise ValueError(
            "Layer dimensions must be positive."
        )

    if rng is None:

        rng = np.random.default_rng(42)

    shape = (fan_in, fan_out)

    if method == "zero":

        weights = np.zeros(
            shape,
            dtype=np.float64
        )

    elif method == "normal":

        weights = rng.normal(
            0.0,
            0.01,
            size=shape
        )

    elif method == "xavier":

        std = np.sqrt(
            2.0 / (fan_in + fan_out)
        )

        weights = rng.normal(
            0.0,
            std,
            size=shape
        )

    elif method == "he":

        std = np.sqrt(
            2.0 / fan_in
        )

        weights = rng.normal(
            0.0,
            std,
            size=shape
        )

    else:

        raise ValueError(
            f"Unknown initialization: {method}"
        )

    biases = np.zeros(
        fan_out,
        dtype=np.float64
    )

    return weights, biases
