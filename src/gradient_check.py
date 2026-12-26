import numpy as np


def numerical_gradient(
    function,
    parameters,
    epsilon=1e-5
):

    parameters = np.asarray(
        parameters,
        dtype=np.float64
    )

    if parameters.size == 0:

        raise ValueError(
            "Parameters must not be empty."
        )

    if not np.isfinite(parameters).all():

        raise ValueError(
            "Parameters must be finite."
        )

    if (
        not np.isfinite(epsilon)
        or epsilon <= 0
    ):

        raise ValueError(
            "Epsilon must be finite and positive."
        )

    working = parameters.copy()

    gradient = np.zeros_like(
        working
    )

    for index in np.ndindex(
        working.shape
    ):

        original = working[index]

        working[index] = (
            original + epsilon
        )

        positive_loss = float(
            function(working)
        )

        working[index] = (
            original - epsilon
        )

        negative_loss = float(
            function(working)
        )

        working[index] = original

        if not (
            np.isfinite(positive_loss)
            and np.isfinite(negative_loss)
        ):

            raise FloatingPointError(
                "Nonfinite loss during gradient checking."
            )

        gradient[index] = (
            positive_loss - negative_loss
        ) / (2.0 * epsilon)

    return gradient


def compare_gradients(
    analytical,
    numerical,
    atol=1e-7,
    rtol=1e-5
):

    analytical = np.asarray(
        analytical,
        dtype=np.float64
    )

    numerical = np.asarray(
        numerical,
        dtype=np.float64
    )

    if analytical.shape != numerical.shape:

        raise ValueError(
            "Gradient shapes must match."
        )

    if analytical.size == 0:

        raise ValueError(
            "Gradients must not be empty."
        )

    if not (
        np.isfinite(analytical).all()
        and np.isfinite(numerical).all()
    ):

        raise ValueError(
            "Gradients must be finite."
        )

    difference = analytical - numerical

    absolute_error = np.abs(
        difference
    )

    denominator = max(
        1e-12,
        np.linalg.norm(analytical)
        + np.linalg.norm(numerical)
    )

    relative_error = (
        np.linalg.norm(difference)
        / denominator
    )

    return {
        "maximum_absolute_error": float(
            absolute_error.max()
        ),
        "mean_absolute_error": float(
            absolute_error.mean()
        ),
        "relative_l2_error": float(
            relative_error
        ),
        "checked_elements": int(
            analytical.size
        ),
        "passed": bool(
            np.allclose(
                analytical,
                numerical,
                atol=atol,
                rtol=rtol
            )
        )
    }


def gradient_check(
    function,
    analytical_gradient,
    parameters,
    epsilon=1e-5,
    atol=1e-7,
    rtol=1e-5
):

    numerical = numerical_gradient(
        function,
        parameters,
        epsilon
    )

    result = compare_gradients(
        analytical_gradient,
        numerical,
        atol,
        rtol
    )

    return numerical, result
