import numpy as np
import time

try:
    from .gradient_clipping import (
        clip_gradients,
        global_gradient_norm
    )
except ImportError:
    from gradient_clipping import (
        clip_gradients,
        global_gradient_norm
    )


def evaluate(model, X, Y, batch_size=512):

    if len(X) != len(Y) or len(X) == 0:

        raise ValueError("Invalid evaluation data.")

    if batch_size <= 0:

        raise ValueError("Invalid batch size.")

    total_loss = 0.0
    correct = 0

    for start in range(0, len(X), batch_size):

        xb = X[start:start + batch_size]
        yb = Y[start:start + batch_size]

        probabilities = model.forward(
            xb,
            training=False
        )

        total_loss += (
            model.data_loss(yb) * len(xb)
        )

        correct += int(
            np.sum(
                probabilities.argmax(axis=1)
                == yb.argmax(axis=1)
            )
        )

    return {
        "loss": total_loss / len(X),
        "accuracy": correct / len(X)
    }


def train_regularized_epoch(
    model,
    optimizer,
    X,
    Y,
    batch_size,
    seed,
    clipping_norm=5.0
):

    if len(X) != len(Y) or len(X) == 0:

        raise ValueError("Invalid training data.")

    if batch_size <= 0:

        raise ValueError("Invalid batch size.")

    rng = np.random.default_rng(seed)

    indices = rng.permutation(len(X))

    updates = 0
    clipping_events = 0
    gradient_norms = []
    total_objective = 0.0

    start_time = time.perf_counter()

    for start in range(0, len(X), batch_size):

        batch_indices = indices[
            start:start + batch_size
        ]

        xb = X[batch_indices]
        yb = Y[batch_indices]

        probabilities = model.forward(
            xb,
            training=True
        )

        objective = (
            model.data_loss(yb)
            + model.regularization_loss()
        )

        if not np.isfinite(objective):

            raise FloatingPointError(
                "Nonfinite training objective."
            )

        gradients = model.backward(
            probabilities,
            yb
        )

        gradient_norms.append(
            global_gradient_norm(gradients)
        )

        if clipping_norm is not None:

            gradients, report = clip_gradients(
                gradients,
                clipping_norm
            )

            clipping_events += int(
                report["was_clipped"]
            )

        optimizer.step(
            dict(model.named_parameters()),
            gradients
        )

        updates += 1

        total_objective += (
            objective * len(xb)
        )

    return {
        "mean_training_objective": (
            total_objective / len(X)
        ),
        "updates": updates,
        "clipping_events": clipping_events,
        "mean_gradient_norm": float(
            np.mean(gradient_norms)
        ),
        "elapsed_seconds": (
            time.perf_counter() - start_time
        )
    }
