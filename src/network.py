import numpy as np

try:
    from .dense import Dense
except ImportError:
    from dense import Dense


class NeuralNetwork:

    def __init__(
        self,
        architecture,
        activations,
        initializations,
        seed=42
    ):

        if len(architecture) < 2:

            raise ValueError(
                "At least two layer dimensions required."
            )

        layer_count = len(architecture) - 1

        if len(activations) != layer_count:

            raise ValueError(
                "Incorrect activation count."
            )

        if len(initializations) != layer_count:

            raise ValueError(
                "Incorrect initialization count."
            )

        self.architecture = list(architecture)
        self.activations = list(activations)
        self.initializations = list(initializations)
        self.seed = seed

        rng = np.random.default_rng(seed)

        self.layers = []

        for index in range(layer_count):

            self.layers.append(
                Dense(
                    architecture[index],
                    architecture[index + 1],
                    activation=activations[index],
                    initialization=initializations[index],
                    rng=rng
                )
            )


    def forward(self, X):

        output = np.asarray(
            X,
            dtype=np.float64
        )

        for layer in self.layers:

            output = layer.forward(output)

        return output


    def predict(self, X):

        return np.argmax(
            self.forward(X),
            axis=1
        )


    def parameter_count(self):

        return sum(
            layer.parameter_count()
            for layer in self.layers
        )


    def state_dict(self):

        return {
            "architecture": self.architecture,
            "activations": self.activations,
            "initializations": self.initializations,
            "seed": self.seed,
            "layers": [
                {
                    "weights": layer.weights.tolist(),
                    "biases": layer.biases.tolist()
                }
                for layer in self.layers
            ]
        }


    @classmethod
    def from_state_dict(cls, state):

        model = cls(
            state["architecture"],
            state["activations"],
            state["initializations"],
            state["seed"]
        )

        if len(state["layers"]) != len(model.layers):

            raise ValueError(
                "Incorrect serialized layer count."
            )

        for layer, saved in zip(
            model.layers,
            state["layers"]
        ):

            W = np.asarray(
                saved["weights"],
                dtype=np.float64
            )

            b = np.asarray(
                saved["biases"],
                dtype=np.float64
            )

            if W.shape != layer.weights.shape:

                raise ValueError(
                    "Invalid serialized weight shape."
                )

            if b.shape != layer.biases.shape:

                raise ValueError(
                    "Invalid serialized bias shape."
                )

            if not (
                np.isfinite(W).all()
                and np.isfinite(b).all()
            ):

                raise ValueError(
                    "Serialized parameters must be finite."
                )

            layer.weights = W.copy()
            layer.biases = b.copy()

        return model
