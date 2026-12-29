import sys
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent

REPO_ROOT = ROOT.parent

SOURCE_DIR = REPO_ROOT / "src"

sys.path.insert(0, str(SOURCE_DIR))

from image_preprocessing import (
    load_uploaded_image,
    prepare_uploaded_digit
)

from application_inference import (
    load_application_model,
    classify_digit
)


st.set_page_config(
    page_title="Handwritten Digit Recognizer",
    page_icon="🔢",
    layout="centered"
)

st.title("Handwritten Digit Recognizer")

st.caption(
    "NeuralNetwork-FromScratch | NumPy inference"
)

st.write(
    "Upload an image containing one handwritten "
    "digit from 0 to 9."
)

MODEL_PATH = (
    REPO_ROOT /
    "models" /
    "day10_application_model.json"
)

CONFIG_PATH = ROOT / "application_config.json"


@st.cache_data
def read_verified_assets(
    model_path,
    config_path,
    model_mtime,
    config_mtime
):

    # Cache only immutable file bytes.
    return (
        Path(model_path).read_bytes(),
        Path(config_path).read_bytes()
    )


try:

    model, config = load_application_model(
        MODEL_PATH,
        CONFIG_PATH
    )

except Exception as error:

    st.error(
        "Unable to restore the verified model."
    )

    st.code(str(error))

    st.stop()


with st.sidebar:

    st.header("About the model")

    st.write(
        "Built from scratch using NumPy."
    )

    st.write(
        "Researcher: Darma"
    )

    st.write(
        f"Selected research day: "
        f"{config['selected_research_day']}"
    )

    st.write(
        f"Architecture: "
        f"{config['architecture']}"
    )

    st.metric(
        "MNIST benchmark accuracy",
        f"{config['benchmark_test_accuracy']:.2%}"
    )

    st.metric(
        "Trainable parameters",
        f"{config['parameter_count']:,}"
    )

    st.caption(
        "Benchmark accuracy does not guarantee "
        "accuracy on photographs or unfamiliar handwriting."
    )


uploaded_file = st.file_uploader(
    "Upload a PNG or JPEG image",
    type=["png", "jpg", "jpeg"]
)

polarity = st.selectbox(
    "Digit and background",
    options=[
        "auto",
        "dark_on_light",
        "light_on_dark"
    ],
    format_func=lambda value: {
        "auto": "Automatically detect",
        "dark_on_light": "Dark digit on light background",
        "light_on_dark": "Light digit on dark background"
    }[value]
)

if uploaded_file is not None:

    try:

        original = load_uploaded_image(
            uploaded_file.getvalue()
        )

        processed = prepare_uploaded_digit(
            original,
            polarity=polarity
        )

        first, second = st.columns(2)

        with first:

            st.image(
                original,
                caption="Uploaded image",
                width=240
            )

        with second:

            st.image(
                processed,
                caption="Processed 28 x 28 digit",
                width=240,
                clamp=True
            )

        if st.button(
            "Recognize digit",
            type="primary"
        ):

            result = classify_digit(
                model,
                processed
            )

            st.metric(
                "Predicted digit",
                result["predicted_digit"]
            )

            st.metric(
                "Model confidence",
                f"{result['confidence']:.2%}"
            )

            probabilities = pd.DataFrame({
                "Digit": list(range(10)),
                "Probability": result["probabilities"]
            })

            st.bar_chart(
                probabilities.set_index("Digit")
            )

            st.dataframe(
                probabilities,
                hide_index=True
            )

            st.caption(
                "Confidence is a model probability, "
                "not a guarantee of correctness."
            )

    except (
        ValueError,
        FloatingPointError
    ) as error:

        st.warning(str(error))

else:

    st.info(
        "For best results, upload one clearly written "
        "digit on a plain contrasting background."
    )

st.divider()

st.caption(
    "Educational AI research project. "
    "The classifier is limited to ten digit classes "
    "and cannot reliably detect arbitrary non-digit images."
)
