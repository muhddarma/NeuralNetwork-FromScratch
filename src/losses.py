import numpy as np

EPSILON = 1e-12


def _paired_arrays(predictions, targets):

    predictions = np.asarray(
        predictions,
        dtype=np.float64
    )

    targets = np.asarray(
        targets,
        dtype=np.float64
    )

    if predictions.shape != targets.shape:

        raise ValueError(
            "Predictions and targets must have matching shapes."
        )

    if predictions.size == 0:

        raise ValueError(
            "Inputs must not be empty."
        )

    if not (
        np.isfinite(predictions).all()
        and np.isfinite(targets).all()
    ):

        raise ValueError(
            "Inputs must be finite."
        )

    return predictions, targets


def mse(predictions, targets):

    p, y = _paired_arrays(
        predictions, targets
    )

    return float(
        np.mean((p - y) ** 2)
    )


def mse_gradient(predictions, targets):

    p, y = _paired_arrays(
        predictions, targets
    )

    return 2.0 * (p - y) / p.size


def mae(predictions, targets):

    p, y = _paired_arrays(
        predictions, targets
    )

    return float(
        np.mean(np.abs(p - y))
    )


def mae_gradient(predictions, targets):

    p, y = _paired_arrays(
        predictions, targets
    )

    return np.sign(p - y) / p.size


def _binary_targets(targets):

    if not np.isin(targets, [0, 1]).all():

        raise ValueError(
            "Binary targets must contain only 0 or 1."
        )


def binary_cross_entropy(
    probabilities,
    targets,
    epsilon=EPSILON
):

    p, y = _paired_arrays(
        probabilities, targets
    )

    _binary_targets(y)

    if np.any((p < 0) | (p > 1)):

        raise ValueError(
            "Probabilities must be between 0 and 1."
        )

    if not 0 < epsilon < 0.5:

        raise ValueError(
            "Invalid probability epsilon."
        )

    clipped = np.clip(
        p,
        epsilon,
        1.0 - epsilon
    )

    return float(
        -np.mean(
            y * np.log(clipped)
            +
            (1.0 - y) * np.log1p(-clipped)
        )
    )


def binary_cross_entropy_gradient(
    probabilities,
    targets,
    epsilon=EPSILON
):

    p, y = _paired_arrays(
        probabilities, targets
    )

    _binary_targets(y)

    if np.any((p < 0) | (p > 1)):

        raise ValueError(
            "Invalid probabilities."
        )

    if not 0 < epsilon < 0.5:

        raise ValueError(
            "Invalid probability epsilon."
        )

    clipped = np.clip(
        p,
        epsilon,
        1.0 - epsilon
    )

    gradient = (
        -y / clipped
        +
        (1.0 - y) / (1.0 - clipped)
    ) / p.size

    interior = (
        (p > epsilon)
        &
        (p < 1.0 - epsilon)
    )

    return np.where(
        interior,
        gradient,
        0.0
    )


def stable_sigmoid(logits):

    z = np.asarray(
        logits,
        dtype=np.float64
    )

    output = np.empty_like(z)

    positive = z >= 0
    negative = ~positive

    output[positive] = (
        1.0 / (1.0 + np.exp(-z[positive]))
    )

    exp_z = np.exp(z[negative])

    output[negative] = (
        exp_z / (1.0 + exp_z)
    )

    return output


def binary_cross_entropy_with_logits(
    logits,
    targets
):

    z, y = _paired_arrays(
        logits, targets
    )

    _binary_targets(y)

    losses = (
        np.maximum(z, 0.0)
        - z * y
        + np.log1p(
            np.exp(-np.abs(z))
        )
    )

    return float(
        np.mean(losses)
    )


def binary_cross_entropy_logits_gradient(
    logits,
    targets
):

    z, y = _paired_arrays(
        logits, targets
    )

    _binary_targets(y)

    return (
        stable_sigmoid(z) - y
    ) / z.size


def one_hot(labels, num_classes):

    labels = np.asarray(labels)

    if (
        not isinstance(
            num_classes,
            (int, np.integer)
        )
        or num_classes < 2
    ):

        raise ValueError(
            "num_classes must be an integer >= 2."
        )

    if labels.ndim != 1 or labels.size == 0:

        raise ValueError(
            "Labels must be a nonempty vector."
        )

    if not np.issubdtype(
        labels.dtype,
        np.integer
    ):

        raise ValueError(
            "Labels must be integers."
        )

    if np.any(
        (labels < 0)
        |
        (labels >= num_classes)
    ):

        raise ValueError(
            "Class index outside valid range."
        )

    encoded = np.zeros(
        (len(labels), num_classes),
        dtype=np.float64
    )

    encoded[
        np.arange(len(labels)),
        labels
    ] = 1.0

    return encoded


def _categorical_arrays(
    predictions,
    targets
):

    p, y = _paired_arrays(
        predictions, targets
    )

    if p.ndim != 2 or p.shape[1] < 2:

        raise ValueError(
            "Expected shape (batch, classes)."
        )

    if np.any(y < 0):

        raise ValueError(
            "Targets must be nonnegative."
        )

    if not np.allclose(
        y.sum(axis=1),
        1.0,
        atol=1e-10,
        rtol=0
    ):

        raise ValueError(
            "Target rows must sum to one."
        )

    return p, y


def categorical_cross_entropy(
    probabilities,
    targets,
    epsilon=EPSILON
):

    p, y = _categorical_arrays(
        probabilities, targets
    )

    if np.any((p < 0) | (p > 1)):

        raise ValueError(
            "Invalid probabilities."
        )

    if not 0 < epsilon < 0.5:

        raise ValueError(
            "Invalid probability epsilon."
        )

    if not np.allclose(
        p.sum(axis=1),
        1.0,
        atol=1e-10,
        rtol=0
    ):

        raise ValueError(
            "Probability rows must sum to one."
        )

    clipped = np.clip(
        p,
        epsilon,
        1.0
    )

    return float(
        -np.sum(
            y * np.log(clipped)
        ) / len(p)
    )


def categorical_cross_entropy_gradient(
    probabilities,
    targets,
    epsilon=EPSILON
):

    p, y = _categorical_arrays(
        probabilities, targets
    )

    if np.any((p < 0) | (p > 1)):

        raise ValueError(
            "Invalid probabilities."
        )

    if not 0 < epsilon < 0.5:

        raise ValueError(
            "Invalid probability epsilon."
        )

    if not np.allclose(
        p.sum(axis=1),
        1.0,
        atol=1e-10,
        rtol=0
    ):

        raise ValueError(
            "Probability rows must sum to one."
        )

    clipped = np.clip(
        p,
        epsilon,
        1.0
    )

    gradient = (
        -y / clipped
    ) / len(p)

    return np.where(
        p > epsilon,
        gradient,
        0.0
    )


def log_softmax(logits):

    z = np.asarray(
        logits,
        dtype=np.float64
    )

    if z.ndim != 2 or z.size == 0:

        raise ValueError(
            "Expected nonempty two-dimensional logits."
        )

    if not np.isfinite(z).all():

        raise ValueError(
            "Logits must be finite."
        )

    shifted = z - np.max(
        z,
        axis=1,
        keepdims=True
    )

    return shifted - np.log(
        np.sum(
            np.exp(shifted),
            axis=1,
            keepdims=True
        )
    )


def categorical_cross_entropy_with_logits(
    logits,
    targets
):

    z, y = _categorical_arrays(
        logits, targets
    )

    return float(
        -np.sum(
            y * log_softmax(z)
        ) / len(z)
    )


def categorical_cross_entropy_logits_gradient(
    logits,
    targets
):

    z, y = _categorical_arrays(
        logits, targets
    )

    probabilities = np.exp(
        log_softmax(z)
    )

    return (
        probabilities - y
    ) / len(z)
