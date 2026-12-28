import numpy as np

try:
    from .regularization import (
        dropout_forward,
        dropout_backward,
        l2_penalty,
        l2_gradient
    )
except ImportError:
    from regularization import (
        dropout_forward,
        dropout_backward,
        l2_penalty,
        l2_gradient
    )


class RegularizedNetwork:

    def __init__(
        self,
        architecture,
        dropout_rate=0.0,
        l2_coefficient=0.0,
        seed=42
    ):

        self.architecture = list(architecture)

        if (
            len(self.architecture) < 2
            or any(n <= 0 for n in self.architecture)
        ):

            raise ValueError("Invalid architecture.")

        if not 0 <= dropout_rate < 1:

            raise ValueError("Invalid dropout rate.")

        if (
            not np.isfinite(l2_coefficient)
            or l2_coefficient < 0
        ):

            raise ValueError("Invalid L2 coefficient.")

        self.dropout_rate = float(dropout_rate)
        self.l2_coefficient = float(l2_coefficient)
        self.seed = int(seed)

        self.rng = np.random.default_rng(seed)

        self.parameters = {}
        self.gradients = {}
        self.cache = []

        for layer in range(
            len(self.architecture) - 1
        ):

            fan_in = self.architecture[layer]
            fan_out = self.architecture[layer + 1]

            is_output = (
                layer == len(self.architecture) - 2
            )

            scale = (
                np.sqrt(2 / (fan_in + fan_out))
                if is_output
                else np.sqrt(2 / fan_in)
            )

            self.parameters[f"W{layer}"] = (
                self.rng.normal(
                    0,
                    scale,
                    size=(fan_in, fan_out)
                )
            )

            self.parameters[f"b{layer}"] = (
                np.zeros((1, fan_out))
            )

        self.last_logits = None


    def forward(self, X, training=False):

        A = np.asarray(
            X,
            dtype=np.float64
        )

        self.cache = []

        for layer in range(
            len(self.architecture) - 1
        ):

            previous = A

            W = self.parameters[f"W{layer}"]
            b = self.parameters[f"b{layer}"]

            Z = previous @ W + b

            is_output = (
                layer == len(self.architecture) - 2
            )

            if is_output:

                self.last_logits = Z

                shifted = (
                    Z - Z.max(
                        axis=1,
                        keepdims=True
                    )
                )

                exp_values = np.exp(shifted)

                A = exp_values / exp_values.sum(
                    axis=1,
                    keepdims=True
                )

                mask = None

            else:

                A = np.maximum(Z, 0)

                A, mask = dropout_forward(
                    A,
                    self.dropout_rate,
                    self.rng,
                    training=training
                )

            self.cache.append(
                (previous, Z, mask)
            )

        return A


    def data_loss(self, targets):

        Z = self.last_logits

        shifted = Z - Z.max(
            axis=1,
            keepdims=True
        )

        log_probabilities = (
            shifted
            - np.log(
                np.exp(shifted).sum(
                    axis=1,
                    keepdims=True
                )
            )
        )

        return float(
            -np.sum(
                targets * log_probabilities
            ) / len(targets)
        )


    def regularization_loss(self):

        weights = [
            value
            for name, value in self.parameters.items()
            if name.startswith("W")
        ]

        return l2_penalty(
            weights,
            self.l2_coefficient
        )


    def backward(self, probabilities, targets):

        dZ = (
            probabilities - targets
        ) / len(targets)

        self.gradients = {}

        for layer in reversed(
            range(len(self.architecture) - 1)
        ):

            previous, Z, mask = self.cache[layer]

            W = self.parameters[f"W{layer}"]

            self.gradients[f"W{layer}"] = (
                previous.T @ dZ
                + l2_gradient(
                    W,
                    self.l2_coefficient
                )
            )

            self.gradients[f"b{layer}"] = (
                dZ.sum(
                    axis=0,
                    keepdims=True
                )
            )

            if layer > 0:

                dA = dZ @ W.T

                _, previous_Z, previous_mask = (
                    self.cache[layer - 1]
                )

                dA = dropout_backward(
                    dA,
                    previous_mask
                )

                dZ = dA * (previous_Z > 0)

        return self.gradients


    def named_parameters(self):

        return self.parameters.items()


    def named_gradients(self):

        return self.gradients.items()


    def parameter_count(self):

        return sum(
            value.size
            for value in self.parameters.values()
        )


    def state_dict(self):

        return {
            "architecture": self.architecture,
            "dropout_rate": self.dropout_rate,
            "l2_coefficient": self.l2_coefficient,
            "seed": self.seed,
            "rng_state": self.rng.bit_generator.state,
            "parameters": {
                name: value.tolist()
                for name, value in self.parameters.items()
            }
        }


    @classmethod
    def from_state_dict(cls, state):

        model = cls(
            architecture=state["architecture"],
            dropout_rate=state["dropout_rate"],
            l2_coefficient=state["l2_coefficient"],
            seed=state["seed"]
        )

        if set(state["parameters"]) != set(
            model.parameters
        ):

            raise ValueError(
                "Checkpoint parameter names mismatch."
            )

        for name, values in state["parameters"].items():

            restored = np.asarray(
                values,
                dtype=np.float64
            )

            if restored.shape != model.parameters[name].shape:

                raise ValueError(
                    "Checkpoint parameter shape mismatch."
                )

            if not np.isfinite(restored).all():

                raise ValueError(
                    "Nonfinite checkpoint parameter."
                )

            model.parameters[name][...] = restored

        model.rng.bit_generator.state = (
            state["rng_state"]
        )

        return model
