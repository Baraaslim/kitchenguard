"""Export a model to TensorRT FP16.

TensorRT compiles a model for the exact GPU in this machine, so the .engine file
cannot be copied to a different GPU. Export it again there.

Run from the project folder:
    edge/.venv/Scripts/python tools/export_tensorrt.py
"""

import argparse
import shutil
import sys
from pathlib import Path

from ultralytics import YOLO

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "edge"))

from kitchenguard.config import project_path  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description="Export a YOLO model to TensorRT")
    parser.add_argument("--model", default="edge/models/yolo26n-pose.pt")
    parser.add_argument("--imgsz", type=int, nargs=2, default=[480, 640], metavar=("HEIGHT", "WIDTH"),
                        help="fixed input size; 480 640 matches the 640x480 camera")
    parser.add_argument("--precision", type=int, choices=[16, 32], default=16)
    args = parser.parse_args()

    weights = project_path(args.model)
    if not weights.exists():
        raise SystemExit(f"Model not found: {weights}")

    # simplify=False: TensorRT does its own graph optimization.
    engine = Path(YOLO(str(weights)).export(
        format="engine", quantize=args.precision, imgsz=args.imgsz, device=0, simplify=False))
    target = weights.with_name(f"{weights.stem}-fp{args.precision}.engine")
    shutil.move(engine, target)
    weights.with_suffix(".onnx").unlink(missing_ok=True)  # only needed during the export
    print(f"Saved {target}")


if __name__ == "__main__":
    main()
