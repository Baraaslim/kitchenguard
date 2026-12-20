"""Save a YOLOE model that looks only for aprons and gloves.

YOLOE is an open-vocabulary model: it finds objects by name without training. The
names go through a text encoder once, here, and the result is stored in the model,
so the edge app does not need the text encoder.

Needs one extra package, only for this tool:
    edge/.venv/Scripts/python -m pip install git+https://github.com/ultralytics/CLIP.git
Run from the project folder:
    edge/.venv/Scripts/python tools/prepare_ppe_vocabulary.py
"""

import os
import sys
from pathlib import Path

from ultralytics import YOLOE

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "edge"))

from kitchenguard.config import PROJECT_ROOT  # noqa: E402

NAMES = ["apron", "glove"]


def main():
    models = PROJECT_ROOT / "edge" / "models"
    models.mkdir(parents=True, exist_ok=True)
    os.chdir(models)  # downloads land here, next to the other models
    model = YOLOE("yoloe-26s-seg.pt")
    model.set_classes(NAMES)
    model.save("yoloe_apron_glove.pt")
    print(f"Saved {models / 'yoloe_apron_glove.pt'} with classes {NAMES}")


if __name__ == "__main__":
    main()
