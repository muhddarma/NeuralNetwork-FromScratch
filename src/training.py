import numpy as np
import time


class EarlyStopping:

    def __init__(
        self,
        patience=20,
        min_delta=1e-7
    ):

        if patience <= 0:

            raise ValueError(
                "Patience must be positive."
            )

        if min_delta < 0:

            raise ValueError(
                "Minimum improvement cannot be negative."
            )

        self.patience = int(patience)

        self.min_delta = float(min_delta)

        self.best_loss = np.inf

        self.best_epoch = 0

        self.bad_epochs = 0

        self.stopped = False


    def update(self, validation_loss, epoch):

        if not np.isfinite(validation_loss):

            raise ValueError(
                "Validation loss must be finite."
            )

        improved = (
            validation_loss
            < self.best_loss - self.min_delta
        )

        if improved:

            self.best_loss = float(
                validation_loss
            )

            self.best_epoch = int(epoch)

            self.bad_epochs = 0

        else:

            self.bad_epochs += 1

        self.stopped = (
            self.bad_epochs >= self.patience
        )

        return {
            "improved": bool(improved),
            "stop": bool(self.stopped),
            "best_loss": float(self.best_loss),
            "best_epoch": self.best_epoch,
            "bad_epochs": self.bad_epochs
        }


def calculate_binary_loss(
    model,
    X,
    y,
    loss_function
):

    model.forward(X)

    logits = model.layers[-1].last_z

    return float(
        loss_function(logits, y)
    )


def calculate_accuracy(
    model,
    X,
    y
):

    probabilities = model.forward(X)

    predictions = (
        probabilities >= 0.5
    ).astype(np.int64)

    return float(
        np.mean(predictions == y)
    )


def train_epoch(
    model,
    optimizer,
    X,
    y,
    batch_size,
    loss_function,
    gradient_function,
    seed=42,
    clipping_norm=None
):

    X = np.asarray(
        X,
        dtype=np.float64
    )

    y = np.asarray(
        y,
        dtype=np.float64
    )

    if len(X) != len(y) or len(X) == 0:

        raise ValueError(
            "Invalid training dataset."
        )

    if batch_size <= 0:

        raise ValueError(
            "Batch size must be positive."
        )

    rng = np.random.default_rng(seed)

    indices = rng.permutation(
        len(X)
    )

    X = X[indices]

    y = y[indices]

    weighted_loss = 0.0

    updates = 0

    clipping_events = 0

    gradient_norms = []

    start_time = time.perf_counter()

    for start in range(
        0,
        len(X),
        batch_size
    ):

        end = min(
            start + batch_size,
            len(X)
        )

        xb = X[start:end]

        yb = y[start:end]

        model.forward(xb)

        logits = model.layers[-1].last_z

        batch_loss = loss_function(
            logits,
            yb
        )

        output_gradient = gradient_function(
            logits,
            yb
        )

        model.backward(
            output_gradient,
            output_is_preactivation=True
        )

        gradients = {
            name: value.copy()
            for name, value in model.named_gradients()
        }

        gradient_norms.append(
            global_norm(gradients)
        )

        if clipping_norm is not None:

            gradients, report = clip(
                gradients,
                clipping_norm
            )

            clipping_events += int(
                report["was_clipped"]
            )

        optimizer.step(
            {
                name: value
                for name, value in model.named_parameters()
            },
            gradients
        )

        weighted_loss += (
            float(batch_loss) * len(xb)
        )

        updates += 1

    return {
        "mean_batch_loss": (
            weighted_loss / len(X)
        ),
        "optimizer_updates": updates,
        "mean_gradient_norm": float(
            np.mean(gradient_norms)
        ),
        "maximum_gradient_norm": float(
            np.max(gradient_norms)
        ),
        "clipping_events": clipping_events,
        "elapsed_seconds": (
            time.perf_counter() - start_time
        )
    }


def global_norm(gradients):

    total = 0.0

    for gradient in gradients.values():

        total += float(
            np.sum(
                np.asarray(gradient) ** 2
            )
        )

    return float(
        np.sqrt(total)
    )


def clip(gradients, max_norm):

    try:
        from .gradient_clipping import clip_gradients
    except ImportError:
        from gradient_clipping import clip_gradients

    return clip_gradients(
        gradients,
        max_norm
    )


def classification_metrics(
    y_true,
    y_pred
):

    y_true = np.asarray(
        y_true
    ).reshape(-1)

    y_pred = np.asarray(
        y_pred
    ).reshape(-1)

    if len(y_true) != len(y_pred):

        raise ValueError(
            "Target and prediction lengths differ."
        )

    if not np.isin(y_true, [0, 1]).all():

        raise ValueError(
            "Targets must be binary."
        )

    if not np.isin(y_pred, [0, 1]).all():

        raise ValueError(
            "Predictions must be binary."
        )

    tp = int(
        np.sum(
            (y_true == 1)
            & (y_pred == 1)
        )
    )

    tn = int(
        np.sum(
            (y_true == 0)
            & (y_pred == 0)
        )
    )

    fp = int(
        np.sum(
            (y_true == 0)
            & (y_pred == 1)
        )
    )

    fn = int(
        np.sum(
            (y_true == 1)
            & (y_pred == 0)
        )
    )

    precision = (
        tp / (tp + fp)
        if tp + fp else 0.0
    )

    recall = (
        tp / (tp + fn)
        if tp + fn else 0.0
    )

    f1 = (
        2 * precision * recall
        / (precision + recall)
        if precision + recall else 0.0
    )

    accuracy = (
        (tp + tn) / len(y_true)
    )

    return {
        "accuracy": float(accuracy),
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "true_positive": tp,
        "true_negative": tn,
        "false_positive": fp,
        "false_negative": fn
    }
