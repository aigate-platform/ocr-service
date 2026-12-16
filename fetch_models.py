"""Stage pinned Paddle inference files before starting the offline service."""
import os
from pathlib import Path
from urllib.request import urlopen

from ocr.engine import DETECTOR, RECOGNIZER

REVISIONS = {
    DETECTOR: "0d63e78e2b680928f6b1747d76a08db6e645efb7",
    RECOGNIZER: "7553801264d3379d8d2e854971989e5e26c22e03",
}


def fetch(root: Path) -> None:
    for name, revision in REVISIONS.items():
        folder = root / name
        folder.mkdir(parents=True, exist_ok=True)
        for filename in ("inference.json", "inference.yml", "inference.pdiparams"):
            url = f"https://huggingface.co/PaddlePaddle/{name}/resolve/{revision}/{filename}"
            with urlopen(url, timeout=90) as response:
                data = response.read()
            (folder / filename).write_bytes(data)
            print(name, filename, len(data))


if __name__ == "__main__":
    fetch(Path(os.getenv("OCR_MODEL_DIR", "models")))
