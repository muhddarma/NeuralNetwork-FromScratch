import numpy as np


def l2_penalty(weights, coefficient):

    if (
        not np.isfinite(coefficient)
        or coefficient < 0
    ):

        raise ValueError(
            "Invalid L2 coefficient."
        )

    return float(
        0.5 * coefficient * sum(
            np.sum(np.asarray(w) ** 2)
            for w in weights
        )
    )


def l2_gradient(weight, coefficient):

    if (
        not np.isfinite(coefficient)
        or coefficient < 0
    ):

        raise ValueError(
            "Invalid L2 coefficient."
        )

    return coefficient * np.asarray(weight)


def dropout_forward(
    activations,
    rate,
    rng,
    training=True
):

    if (
        not np.isfinite(rate)
        or not 0 <= rate < 1
    ):

        raise ValueError(
            "Dropout rate must be in [0, 1)."
        )

    activations = np.asarray(
        activations,
        dtype=np.float64
    )

    if not training or rate == 0:

        return activations.copy(), None

    keep_probability = 1.0 - rate

    mask = (
        rng.random(activations.shape)
        < keep_probability
    ).astype(np.float64)

    mask /= keep_probability

    return activations * mask, mask


def dropout_backward(gradient, mask):

    gradient = np.asarray(
        gradient,
        dtype=np.float64
    )

    if mask is None:

        return gradient.copy()

    if gradient.shape != mask.shape:

        raise ValueError(
            "Dropout mask shape mismatch."
        )

    return gradient * mask
