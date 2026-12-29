import io
import numpy as np

from PIL import Image, ImageOps


MAX_UPLOAD_BYTES = 5 * 1024 * 1024

MAX_IMAGE_PIXELS = 16000000


def load_uploaded_image(content):

    if not isinstance(
        content,
        (bytes, bytearray)
    ):

        raise ValueError(
            "Image content must be bytes."
        )

    if not content:

        raise ValueError("Empty image upload.")

    if len(content) > MAX_UPLOAD_BYTES:

        raise ValueError(
            "Image exceeds the 5 MB upload limit."
        )

    try:

        with Image.open(
            io.BytesIO(content)
        ) as image:

            if image.format not in {
                "PNG", "JPEG"
            }:

                raise ValueError(
                    "Only PNG and JPEG are supported."
                )

            if (
                image.width * image.height
                > MAX_IMAGE_PIXELS
            ):

                raise ValueError(
                    "Image dimensions are too large."
                )

            image = ImageOps.exif_transpose(image)

            if "A" in image.getbands():

                rgba = image.convert("RGBA")

                background = Image.new(
                    "RGBA",
                    rgba.size,
                    "white"
                )

                image = Image.alpha_composite(
                    background,
                    rgba
                )

            return image.convert("L").copy()

    except (
        OSError,
        Image.DecompressionBombError
    ) as error:

        raise ValueError(
            "Invalid or unreadable image."
        ) from error


def prepare_uploaded_digit(
    image,
    polarity="auto"
):

    if not isinstance(image, Image.Image):

        raise ValueError(
            "Expected a PIL image."
        )

    if polarity not in {
        "auto",
        "dark_on_light",
        "light_on_dark"
    }:

        raise ValueError(
            "Invalid background polarity."
        )

    if (
        image.width * image.height
        > MAX_IMAGE_PIXELS
    ):

        raise ValueError(
            "Image dimensions are too large."
        )

    image = image.convert("L")

    image.thumbnail(
        (1024, 1024),
        Image.Resampling.LANCZOS
    )

    pixels = np.asarray(
        image,
        dtype=np.float64
    )

    border = np.concatenate([
        pixels[0],
        pixels[-1],
        pixels[:, 0],
        pixels[:, -1]
    ])

    background = float(
        np.median(border)
    )

    invert = (
        polarity == "dark_on_light"
        or (
            polarity == "auto"
            and background > 127
        )
    )

    if invert:

        pixels = 255 - pixels

    if pixels.max() - pixels.min() < 20:

        raise ValueError(
            "No distinguishable digit detected."
        )

    threshold = max(
        30.0,
        pixels.max() * 0.15
    )

    foreground = pixels > threshold

    if foreground.sum() < 5:

        raise ValueError(
            "Insufficient visible digit content."
        )

    rows, columns = np.where(foreground)

    cropped = pixels[
        rows.min():rows.max() + 1,
        columns.min():columns.max() + 1
    ]

    cropped = np.clip(
        cropped,
        0,
        255
    ).astype(np.uint8)

    digit = Image.fromarray(cropped)

    digit.thumbnail(
        (20, 20),
        Image.Resampling.LANCZOS
    )

    # Enlarge small inputs proportionally.
    scale = 20 / max(digit.size)

    size = tuple(
        max(1, round(value * scale))
        for value in digit.size
    )

    digit = digit.resize(
        size,
        Image.Resampling.LANCZOS
    )

    canvas = Image.new(
        "L",
        (28, 28),
        0
    )

    position = (
        (28 - digit.width) // 2,
        (28 - digit.height) // 2
    )

    canvas.paste(digit, position)

    result = np.asarray(
        canvas,
        dtype=np.uint8
    ).copy()

    if result.max() == 0:

        raise ValueError(
            "No visible digit after preprocessing."
        )

    return result


def prepare_mnist_digit(image):

    image = np.asarray(image)

    if image.shape != (28, 28):

        raise ValueError(
            "Expected a 28 by 28 MNIST image."
        )

    if not np.isfinite(image).all():

        raise ValueError(
            "Nonfinite image values."
        )

    if image.min() < 0 or image.max() > 255:

        raise ValueError(
            "Invalid pixel range."
        )

    return image.astype(np.uint8).copy()
