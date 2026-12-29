import json
import hashlib
from pathlib import Path

import numpy as np

try:
    from .network import NeuralNetwork
    from .regularized_network import RegularizedNetwork
    from .image_preprocessing import prepare_mnist_digit
except ImportError:
    from network import NeuralNetwork
    from regularized_network import RegularizedNetwork
    from image_preprocessing import prepare_mnist_digit


def load_application_model(
    checkpoint_path,
    configuration_path
):

    checkpoint_path = Path(checkpoint_path)

    configuration_path = Path(
        configuration_path
    )

    configuration = json.loads(
        configuration_path.read_text(
            encoding="utf-8"
        )
    )

    checkpoint_bytes = (
        checkpoint_path.read_bytes()
    )

    actual_hash = hashlib.sha256(
        checkpoint_bytes
    ).hexdigest()

    if actual_hash != configuration["model_sha256"]:

        raise ValueError(
            "Model checkpoint SHA-256 mismatch."
        )

    checkpoint = json.loads(
        checkpoint_bytes
    )

    model_type = configuration["model_type"]

    if model_type == "original":

        model_class = NeuralNetwork

    elif model_type == "regularized":

        model_class = RegularizedNetwork

    else:

        raise ValueError(
            "Unsupported model type."
        )

    model = model_class.from_state_dict(
        checkpoint["model"]
    )

    if list(model.architecture) != (
        configuration["architecture"]
    ):

        raise ValueError(
            "Model architecture mismatch."
        )

    if model.parameter_count() != (
        configuration["parameter_count"]
    ):

        raise ValueError(
            "Model parameter count mismatch."
        )

    return model, configuration


def classify_digit(model, image):

    image = prepare_mnist_digit(image)

    features = (
        image.astype(np.float64)
        .reshape(1, 784)
        / 255.0
    )

    probabilities = np.asarray(
        model.forward(features)[0],
        dtype=np.float64
    )

    if probabilities.shape != (10,):

        raise ValueError(
            "Expected ten output probabilities."
        )

    if not np.isfinite(probabilities).all():

        raise FloatingPointError(
            "Nonfinite model probabilities."
        )

    if np.any(
        (probabilities < 0)
        | (probabilities > 1)
    ):

        raise ValueError(
            "Invalid probability range."
        )

    if not np.isclose(
        probabilities.sum(),
        1.0,
        atol=1e-10
    ):

        raise ValueError(
            "Probabilities do not sum to one."
        )

    predicted_digit = int(
        probabilities.argmax()
    )

    return {
        "predicted_digit": predicted_digit,
        "confidence": float(
            probabilities[predicted_digit]
        ),
        "probabilities": probabilities.tolist()
    }
