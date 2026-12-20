"""Compare FPS and latency: PyTorch vs TensorRT.

Every version gets the same frames, already in memory and at the same size, so the
camera and video decoding do not affect the result. The versions take turns over
several rounds, so a GPU that warms up and slows down does not favor one of them.

Run from the project folder, with the laptop plugged in:
    edge/.venv/Scripts/python tools/benchmark.py --source footage/clip.mp4
"""

import argparse
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import psutil
import torch
from ultralytics import YOLO

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "edge"))

from kitchenguard.config import project_path  # noqa: E402

SIZE = (640, 480)  # width, height: same as the camera and the exported engine
WARMUP_FRAMES = 30


def load_frames(source, limit):
    capture = cv2.VideoCapture(str(project_path(source)))
    frames = []
    while len(frames) < limit:
        ok, frame = capture.read()
        if not ok:
            break
        frames.append(cv2.resize(frame, SIZE))
    capture.release()
    if not frames:
        raise SystemExit(f"Cannot read frames from {source}")
    return frames


class Candidate:
    def __init__(self, name, weights, precision):
        self.name = name
        self.options = {"imgsz": [SIZE[1], SIZE[0]], "device": 0, "verbose": False,
                        "quantize": precision}
        self.model = YOLO(str(weights), task="pose")
        self.total_ms, self.inference_ms = [], []

    def predict(self, frame):
        return self.model.predict(frame, **self.options)[0]

    def run(self, frames):
        for i in range(WARMUP_FRAMES):
            self.predict(frames[i % len(frames)])
        for frame in frames:
            start = time.perf_counter()
            result = self.predict(frame)
            self.total_ms.append((time.perf_counter() - start) * 1000)
            self.inference_ms.append(result.speed["inference"])


def box_iou(a, b):
    """Overlap of two boxes: 1 is identical, 0 is no overlap."""
    width = min(a[2], b[2]) - max(a[0], b[0])
    height = min(a[3], b[3]) - max(a[1], b[1])
    shared = max(width, 0) * max(height, 0)
    area = lambda box: (box[2] - box[0]) * (box[3] - box[1])  # noqa: E731
    return shared / (area(a) + area(b) - shared)


def agreement(reference, candidate, frames):
    """How many people found by the reference does the candidate also find?"""
    found = expected = extra = 0
    for frame in frames:
        ours, theirs = [[box for box, conf in zip(r.boxes.xyxy.tolist(), r.boxes.conf.tolist())
                         if conf >= 0.5]
                        for r in (reference.predict(frame), candidate.predict(frame))]
        matched = sum(any(box_iou(a, b) >= 0.9 for b in theirs) for a in ours)
        expected += len(ours)
        found += matched
        extra += max(len(theirs) - matched, 0)
    return found, expected, extra


def main():
    parser = argparse.ArgumentParser(description="Benchmark PyTorch against TensorRT")
    parser.add_argument("--source", required=True, help="video file with people in it")
    parser.add_argument("--model", default="edge/models/yolo26n-pose.pt")
    parser.add_argument("--frames", type=int, default=300)
    parser.add_argument("--rounds", type=int, default=3)
    args = parser.parse_args()

    battery = psutil.sensors_battery()
    if battery is not None and not battery.power_plugged:
        raise SystemExit("Plug the laptop in first: on battery Windows slows the GPU down.")

    weights = project_path(args.model)
    engine = weights.with_name(f"{weights.stem}-fp16.engine")
    if not engine.exists():
        raise SystemExit(f"{engine.name} not found. Run tools/export_tensorrt.py first.")

    frames = load_frames(args.source, args.frames)
    candidates = [Candidate("PyTorch FP32", weights, 32), Candidate("PyTorch FP16", weights, 16),
                  Candidate("TensorRT FP16", engine, 16)]
    for number in range(args.rounds):
        print(f"Round {number + 1} of {args.rounds}")
        for candidate in candidates:
            candidate.run(frames)

    base = np.mean(candidates[0].total_ms)
    print(f"\n{torch.cuda.get_device_name(0)}, {weights.name}, {SIZE[0]}x{SIZE[1]}, "
          f"{len(frames)} frames x {args.rounds} rounds\n")
    print("| Version | Model only (ms) | Full step, mean (ms) | Full step, p95 (ms) | FPS | Speedup "
          "| Same people as FP32 | Extra |")
    print("| --- | --- | --- | --- | --- | --- | --- | --- |")
    for candidate in candidates:
        mean = np.mean(candidate.total_ms)
        found, expected, extra = agreement(candidates[0], candidate, frames)
        print(f"| {candidate.name} | {np.mean(candidate.inference_ms):.1f} | {mean:.1f} "
              f"| {np.percentile(candidate.total_ms, 95):.1f} | {1000 / mean:.0f} "
              f"| {base / mean:.2f}x | {found}/{expected} | {extra} |")


if __name__ == "__main__":
    main()
