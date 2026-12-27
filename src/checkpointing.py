import json
import os
from pathlib import Path


def save_checkpoint(
    path,
    model,
    optimizer,
    metadata
):

    path = Path(path)

    path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    payload = {
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "metadata": metadata
    }

    temporary = path.with_suffix(
        path.suffix + ".tmp"
    )

    temporary.write_text(
        json.dumps(
            payload,
            indent=2,
            allow_nan=False
        ),
        encoding="utf-8"
    )

    os.replace(
        temporary,
        path
    )

    return path


def load_checkpoint(
    path,
    model_class,
    optimizer
):

    path = Path(path)

    if not path.is_file():

        raise FileNotFoundError(
            str(path)
        )

    payload = json.loads(
        path.read_text(
            encoding="utf-8"
        )
    )

    model = model_class.from_state_dict(
        payload["model"]
    )

    optimizer.load_state_dict(
        payload["optimizer"]
    )

    return model, optimizer, payload["metadata"]
