import numpy as np


def global_gradient_norm(gradients):

    total = 0.0

    for name, gradient in gradients.items():

        gradient = np.asarray(
            gradient,
            dtype=np.float64
        )

        if not np.isfinite(gradient).all():

            raise ValueError(
                f"Nonfinite gradient: {name}"
            )

        total += float(
            np.sum(gradient ** 2)
        )

    return float(
        np.sqrt(total)
    )


def clip_gradients(
    gradients,
    max_norm
):

    if (
        not np.isfinite(max_norm)
        or max_norm <= 0
    ):

        raise ValueError(
            "Maximum norm must be positive."
        )

    norm = global_gradient_norm(
        gradients
    )

    if norm > max_norm:

        scale = max_norm / norm

    else:

        scale = 1.0

    clipped = {
        name: np.asarray(
            gradient,
            dtype=np.float64
        ).copy() * scale

        for name, gradient in gradients.items()
    }

    return clipped, {
        "original_norm": norm,
        "clipped_norm": global_gradient_norm(clipped),
        "scale": float(scale),
        "was_clipped": bool(scale < 1.0)
    }
