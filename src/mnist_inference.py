import numpy as np


def preprocess_digit(image):

    image = np.asarray(image)

    if image.shape != (28, 28):

        raise ValueError(
            "Digit image must have shape (28, 28)."
        )

    if not np.isfinite(image).all():

        raise ValueError(
            "Image contains nonfinite pixels."
        )

    if image.min() < 0 or image.max() > 255:

        raise ValueError(
            "Pixel values must be between 0 and 255."
        )

    return (
        image.astype(np.float64)
        .reshape(1, 784)
        / 255.0
    )


def predict_digit(model, image):

    features = preprocess_digit(image)

    probabilities = model.forward(
        features
    )[0]

    if probabilities.shape != (10,):

        raise ValueError(
            "Expected ten output probabilities."
        )

    if not np.isfinite(probabilities).all():

        raise FloatingPointError(
            "Nonfinite output probabilities."
        )

    if not np.isclose(
        probabilities.sum(),
        1.0
    ):

        raise ValueError(
            "Invalid probability distribution."
        )

    predicted_digit = int(
        np.argmax(probabilities)
    )

    return {
        "predicted_digit": predicted_digit,
        "confidence": float(
            probabilities[predicted_digit]
        ),
        "probabilities": probabilities.tolist()
    }
