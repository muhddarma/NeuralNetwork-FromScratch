import numpy as np


def predict_probabilities(
    model,
    X,
    batch_size=512
):

    X = np.asarray(
        X,
        dtype=np.float64
    )

    if X.ndim != 2 or len(X) == 0:

        raise ValueError(
            "Expected nonempty two-dimensional inputs."
        )

    if batch_size <= 0:

        raise ValueError(
            "Batch size must be positive."
        )

    outputs = []

    for start in range(
        0,
        len(X),
        batch_size
    ):

        outputs.append(
            model.forward(
                X[start:start + batch_size]
            ).copy()
        )

    probabilities = np.concatenate(
        outputs,
        axis=0
    )

    if not np.isfinite(probabilities).all():

        raise FloatingPointError(
            "Nonfinite predictions."
        )

    if np.any(
        (probabilities < 0)
        | (probabilities > 1)
    ):

        raise ValueError(
            "Invalid probability range."
        )

    if not np.allclose(
        probabilities.sum(axis=1),
        1.0,
        atol=1e-10
    ):

        raise ValueError(
            "Probability rows must sum to one."
        )

    return probabilities


def evaluate_multiclass(
    model,
    X,
    targets,
    loss_function,
    batch_size=512
):

    if len(X) != len(targets) or len(X) == 0:

        raise ValueError(
            "Invalid evaluation dataset."
        )

    if batch_size <= 0:

        raise ValueError(
            "Invalid batch size."
        )

    weighted_loss = 0.0

    correct = 0

    for start in range(
        0,
        len(X),
        batch_size
    ):

        xb = X[start:start + batch_size]

        yb = targets[start:start + batch_size]

        probabilities = model.forward(xb)

        logits = model.layers[-1].last_z

        loss = loss_function(
            logits,
            yb
        )

        weighted_loss += (
            float(loss) * len(xb)
        )

        correct += int(
            np.sum(
                np.argmax(probabilities, axis=1)
                == np.argmax(yb, axis=1)
            )
        )

    return {
        "loss": weighted_loss / len(X),
        "accuracy": correct / len(X),
        "samples": len(X)
    }


def confusion_matrix(
    y_true,
    y_pred,
    num_classes=10
):

    y_true = np.asarray(y_true).reshape(-1)

    y_pred = np.asarray(y_pred).reshape(-1)

    if len(y_true) != len(y_pred):

        raise ValueError(
            "Prediction and target lengths differ."
        )

    if len(y_true) == 0:

        raise ValueError(
            "Empty classification dataset."
        )

    valid = np.arange(num_classes)

    if not (
        np.isin(y_true, valid).all()
        and np.isin(y_pred, valid).all()
    ):

        raise ValueError(
            "Class index outside valid range."
        )

    matrix = np.zeros(
        (num_classes, num_classes),
        dtype=np.int64
    )

    np.add.at(
        matrix,
        (
            y_true.astype(np.int64),
            y_pred.astype(np.int64)
        ),
        1
    )

    return matrix


def multiclass_metrics(
    y_true,
    y_pred,
    num_classes=10
):

    matrix = confusion_matrix(
        y_true,
        y_pred,
        num_classes
    )

    tp = np.diag(matrix).astype(float)

    support = matrix.sum(axis=1)

    predicted = matrix.sum(axis=0)

    precision = np.divide(
        tp,
        predicted,
        out=np.zeros_like(tp),
        where=predicted != 0
    )

    recall = np.divide(
        tp,
        support,
        out=np.zeros_like(tp),
        where=support != 0
    )

    f1 = np.divide(
        2 * precision * recall,
        precision + recall,
        out=np.zeros_like(tp),
        where=(precision + recall) != 0
    )

    per_class = [
        {
            "digit": digit,
            "precision": float(precision[digit]),
            "recall": float(recall[digit]),
            "f1": float(f1[digit]),
            "support": int(support[digit])
        }

        for digit in range(num_classes)
    ]

    summary = {
        "accuracy": float(tp.sum() / matrix.sum()),
        "macro_precision": float(precision.mean()),
        "macro_recall": float(recall.mean()),
        "macro_f1": float(f1.mean()),
        "weighted_f1": float(
            np.average(f1, weights=support)
        ),
        "correct_predictions": int(tp.sum()),
        "incorrect_predictions": int(
            matrix.sum() - tp.sum()
        ),
        "samples": int(matrix.sum())
    }

    return summary, per_class, matrix
