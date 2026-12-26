import numpy as np


def sigmoid(x):

    x = np.asarray(x, dtype=np.float64)

    result = np.empty_like(x)

    positive = x >= 0
    negative = ~positive

    result[positive] = (
        1.0 / (1.0 + np.exp(-x[positive]))
    )

    exp_x = np.exp(x[negative])

    result[negative] = (
        exp_x / (1.0 + exp_x)
    )

    return result


def sigmoid_derivative(x):

    s = sigmoid(x)

    return s * (1.0 - s)


def tanh(x):

    return np.tanh(
        np.asarray(x, dtype=np.float64)
    )


def tanh_derivative(x):

    return 1.0 - tanh(x) ** 2


def relu(x):

    x = np.asarray(x, dtype=np.float64)

    return np.maximum(0.0, x)


def relu_derivative(x):

    x = np.asarray(x, dtype=np.float64)

    return (x > 0).astype(np.float64)


def leaky_relu(x, alpha=0.01):

    x = np.asarray(x, dtype=np.float64)

    return np.where(
        x >= 0,
        x,
        alpha * x
    )


def leaky_relu_derivative(x, alpha=0.01):

    x = np.asarray(x, dtype=np.float64)

    return np.where(
        x > 0,
        1.0,
        alpha
    )


def softmax(x, axis=-1):

    x = np.asarray(x, dtype=np.float64)

    if x.ndim == 0 or x.size == 0:

        raise ValueError(
            "Softmax requires a nonempty array."
        )

    if not np.isfinite(x).all():

        raise ValueError(
            "Softmax inputs must be finite."
        )

    shifted = x - np.max(
        x,
        axis=axis,
        keepdims=True
    )

    exponentials = np.exp(shifted)

    return exponentials / np.sum(
        exponentials,
        axis=axis,
        keepdims=True
    )


def softmax_jacobian(x):

    x = np.asarray(x, dtype=np.float64)

    if x.ndim != 1:

        raise ValueError(
            "Jacobian requires one vector."
        )

    p = softmax(x)

    return np.diag(p) - np.outer(p, p)


def linear(x):

    return np.asarray(x, dtype=np.float64)


ACTIVATIONS = {
    "sigmoid": sigmoid,
    "tanh": tanh,
    "relu": relu,
    "leaky_relu": leaky_relu,
    "softmax": softmax,
    "linear": linear
}
