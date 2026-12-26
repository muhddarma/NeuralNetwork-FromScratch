import numpy as np

try:
    from .activations import ACTIVATIONS
    from .initialization import initialize_weights
    from .activation_backward import activation_backward
except ImportError:
    from activations import ACTIVATIONS
    from initialization import initialize_weights
    from activation_backward import activation_backward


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

        self.dweights = None
        self.dbiases = None
        self.dinput = None
        self.dz = None


    def forward(self, X):

        X = np.asarray(
            X,
            dtype=np.float64
        )

        if (
            X.ndim != 2
            or X.shape[0] == 0
            or X.shape[1] != self.fan_in
        ):

            raise ValueError(
                "Invalid dense input shape."
            )

        if not np.isfinite(X).all():

            raise ValueError(
                "Inputs must be finite."
            )

        Z = X @ self.weights + self.biases

        A = ACTIVATIONS[
            self.activation_name
        ](Z)

        if not (
            np.isfinite(Z).all()
            and np.isfinite(A).all()
        ):

            raise FloatingPointError(
                "Nonfinite forward computation."
            )

        self.last_input = X.copy()
        self.last_z = Z.copy()
        self.last_output = A.copy()

        self.dweights = None
        self.dbiases = None
        self.dinput = None
        self.dz = None

        return A


    def backward(
        self,
        upstream,
        preactivation_gradient=False
    ):

        if self.last_input is None:

            raise RuntimeError(
                "Forward propagation must run first."
            )

        upstream = np.asarray(
            upstream,
            dtype=np.float64
        )

        if upstream.shape != self.last_z.shape:

            raise ValueError(
                "Incorrect upstream gradient shape."
            )

        if not np.isfinite(upstream).all():

            raise ValueError(
                "Upstream gradients must be finite."
            )

        if preactivation_gradient:

            dZ = upstream.copy()

        else:

            dZ = activation_backward(
                self.activation_name,
                self.last_z,
                upstream
            )

        self.dz = dZ

        self.dweights = (
            self.last_input.T @ dZ
        )

        self.dbiases = np.sum(
            dZ,
            axis=0
        )

        self.dinput = (
            dZ @ self.weights.T
        )

        if not all(
            np.isfinite(value).all()
            for value in [
                self.dweights,
                self.dbiases,
                self.dinput
            ]
        ):

            raise FloatingPointError(
                "Nonfinite dense gradients."
            )

        return self.dinput


    def parameter_count(self):

        return (
            self.weights.size
            + self.biases.size
        )


    def zero_grad(self):

        self.dweights = None
        self.dbiases = None
        self.dinput = None
        self.dz = None
