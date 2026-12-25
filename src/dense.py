import numpy as np

try:
    from .activations import ACTIVATIONS
    from .initialization import initialize_weights
except ImportError:
    from activations import ACTIVATIONS
    from initialization import initialize_weights


class Dense:

    def __init__(
        self,
        fan_in,
        fan_out,
        activation="relu",
        initialization="he",
        rng=None
    ):

        if activation not in ACTIVATIONS:

            raise ValueError(
                f"Unknown activation: {activation}"
            )

        self.fan_in = fan_in
        self.fan_out = fan_out

        self.activation_name = activation
        self.initialization = initialization

        self.weights, self.biases = (
            initialize_weights(
                fan_in,
                fan_out,
                initialization,
                rng
            )
        )

        self.last_input = None
        self.last_z = None
        self.last_output = None


    def forward(self, X):

        X = np.asarray(
            X,
            dtype=np.float64
        )

        if X.ndim != 2:

            raise ValueError(
                "Input must have shape "
                "(batch_size, features)."
            )

        if X.shape[1] != self.fan_in:

            raise ValueError(
                "Incorrect input feature count."
            )

        if not np.isfinite(X).all():

            raise ValueError(
                "Inputs must be finite."
            )

        Z = X @ self.weights + self.biases

        A = ACTIVATIONS[
            self.activation_name
        ](Z)

        if not np.isfinite(A).all():

            raise FloatingPointError(
                "Nonfinite layer output."
            )

        self.last_input = X.copy()
        self.last_z = Z.copy()
        self.last_output = A.copy()

        return A


    def parameter_count(self):

        return (
            self.weights.size
            + self.biases.size
        )
