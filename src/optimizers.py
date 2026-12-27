import numpy as np


class BaseOptimizer:

    def __init__(self, learning_rate=0.01):

        if (
            not np.isfinite(learning_rate)
            or learning_rate <= 0
        ):

            raise ValueError(
                "Learning rate must be positive and finite."
            )

        self.learning_rate = float(learning_rate)

        self.steps = 0


    def validate(self, parameters, gradients):

        if set(parameters) != set(gradients):

            raise ValueError(
                "Parameter and gradient names must match."
            )

        for name in parameters:

            p = np.asarray(
                parameters[name]
            )

            g = np.asarray(
                gradients[name]
            )

            if p.shape != g.shape:

                raise ValueError(
                    f"Shape mismatch: {name}"
                )

            if not (
                np.isfinite(p).all()
                and np.isfinite(g).all()
            ):

                raise ValueError(
                    f"Nonfinite values: {name}"
                )


    def step(self, parameters, gradients):

        raise NotImplementedError


    def state_dict(self):

        return {
            "optimizer": self.__class__.__name__,
            "learning_rate": self.learning_rate,
            "steps": self.steps
        }


    def load_state_dict(self, state):

        if state["optimizer"] != self.__class__.__name__:

            raise ValueError(
                "Optimizer type mismatch."
            )

        if state["learning_rate"] != self.learning_rate:

            raise ValueError(
                "Learning rate mismatch."
            )

        self.steps = int(
            state["steps"]
        )


class SGD(BaseOptimizer):

    def step(self, parameters, gradients):

        self.validate(parameters, gradients)

        for name in parameters:

            parameters[name][...] -= (
                self.learning_rate
                * gradients[name]
            )

        self.steps += 1


class Momentum(BaseOptimizer):

    def __init__(
        self,
        learning_rate=0.01,
        beta=0.9
    ):

        super().__init__(learning_rate)

        if not 0 <= beta < 1:

            raise ValueError(
                "Momentum beta must be in [0, 1)."
            )

        self.beta = float(beta)

        self.velocity = {}


    def step(self, parameters, gradients):

        self.validate(parameters, gradients)

        for name in parameters:

            if name not in self.velocity:

                self.velocity[name] = (
                    np.zeros_like(parameters[name])
                )

            self.velocity[name] = (
                self.beta * self.velocity[name]
                +
                gradients[name]
            )

            parameters[name][...] -= (
                self.learning_rate
                * self.velocity[name]
            )

        self.steps += 1


    def state_dict(self):

        state = super().state_dict()

        state.update({
            "beta": self.beta,
            "velocity": {
                name: value.tolist()
                for name, value in self.velocity.items()
            }
        })

        return state


    def load_state_dict(self, state):

        super().load_state_dict(state)

        if state["beta"] != self.beta:

            raise ValueError(
                "Momentum coefficient mismatch."
            )

        self.velocity = {
            name: np.asarray(
                value,
                dtype=np.float64
            )
            for name, value in state["velocity"].items()
        }


class RMSProp(BaseOptimizer):

    def __init__(
        self,
        learning_rate=0.001,
        beta=0.9,
        epsilon=1e-8
    ):

        super().__init__(learning_rate)

        if not 0 <= beta < 1:

            raise ValueError(
                "RMSProp beta must be in [0, 1)."
            )

        if epsilon <= 0:

            raise ValueError(
                "Epsilon must be positive."
            )

        self.beta = float(beta)

        self.epsilon = float(epsilon)

        self.squared_average = {}


    def step(self, parameters, gradients):

        self.validate(parameters, gradients)

        for name in parameters:

            if name not in self.squared_average:

                self.squared_average[name] = (
                    np.zeros_like(parameters[name])
                )

            self.squared_average[name] = (
                self.beta
                * self.squared_average[name]
                +
                (1 - self.beta)
                * gradients[name] ** 2
            )

            parameters[name][...] -= (
                self.learning_rate
                * gradients[name]
                /
                (
                    np.sqrt(
                        self.squared_average[name]
                    )
                    + self.epsilon
                )
            )

        self.steps += 1


    def state_dict(self):

        state = super().state_dict()

        state.update({
            "beta": self.beta,
            "epsilon": self.epsilon,
            "squared_average": {
                name: value.tolist()
                for name, value in self.squared_average.items()
            }
        })

        return state


    def load_state_dict(self, state):

        super().load_state_dict(state)

        if (
            state["beta"] != self.beta
            or state["epsilon"] != self.epsilon
        ):

            raise ValueError(
                "RMSProp configuration mismatch."
            )

        self.squared_average = {
            name: np.asarray(
                value,
                dtype=np.float64
            )
            for name, value in state["squared_average"].items()
        }


class Adam(BaseOptimizer):

    def __init__(
        self,
        learning_rate=0.001,
        beta1=0.9,
        beta2=0.999,
        epsilon=1e-8
    ):

        super().__init__(learning_rate)

        if not 0 <= beta1 < 1:

            raise ValueError(
                "beta1 must be in [0, 1)."
            )

        if not 0 <= beta2 < 1:

            raise ValueError(
                "beta2 must be in [0, 1)."
            )

        if epsilon <= 0:

            raise ValueError(
                "Epsilon must be positive."
            )

        self.beta1 = float(beta1)

        self.beta2 = float(beta2)

        self.epsilon = float(epsilon)

        self.first_moment = {}

        self.second_moment = {}


    def step(self, parameters, gradients):

        self.validate(parameters, gradients)

        next_step = self.steps + 1

        for name in parameters:

            if name not in self.first_moment:

                self.first_moment[name] = (
                    np.zeros_like(parameters[name])
                )

                self.second_moment[name] = (
                    np.zeros_like(parameters[name])
                )

            self.first_moment[name] = (
                self.beta1 * self.first_moment[name]
                +
                (1 - self.beta1) * gradients[name]
            )

            self.second_moment[name] = (
                self.beta2 * self.second_moment[name]
                +
                (1 - self.beta2) * gradients[name] ** 2
            )

            corrected_first = (
                self.first_moment[name]
                / (1 - self.beta1 ** next_step)
            )

            corrected_second = (
                self.second_moment[name]
                / (1 - self.beta2 ** next_step)
            )

            parameters[name][...] -= (
                self.learning_rate
                * corrected_first
                /
                (
                    np.sqrt(corrected_second)
                    + self.epsilon
                )
            )

        self.steps = next_step


    def state_dict(self):

        state = super().state_dict()

        state.update({
            "beta1": self.beta1,
            "beta2": self.beta2,
            "epsilon": self.epsilon,
            "first_moment": {
                name: value.tolist()
                for name, value in self.first_moment.items()
            },
            "second_moment": {
                name: value.tolist()
                for name, value in self.second_moment.items()
            }
        })

        return state


    def load_state_dict(self, state):

        super().load_state_dict(state)

        if (
            state["beta1"] != self.beta1
            or state["beta2"] != self.beta2
            or state["epsilon"] != self.epsilon
        ):

            raise ValueError(
                "Adam configuration mismatch."
            )

        self.first_moment = {
            name: np.asarray(
                value,
                dtype=np.float64
            )
            for name, value in state["first_moment"].items()
        }

        self.second_moment = {
            name: np.asarray(
                value,
                dtype=np.float64
            )
            for name, value in state["second_moment"].items()
        }


OPTIMIZERS = {
    "sgd": SGD,
    "momentum": Momentum,
    "rmsprop": RMSProp,
    "adam": Adam
}
