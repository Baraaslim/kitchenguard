"""Detect people and keypoints, and give each person a stable ID (ByteTrack)."""

from dataclasses import dataclass

import numpy as np
from ultralytics import YOLO

from .config import project_path


@dataclass
class Person:
    track_id: int          # anonymous number, not an identity
    box: np.ndarray        # x1, y1, x2, y2 in pixels
    confidence: float
    keypoints: np.ndarray  # 17 rows of x, y, confidence


class PersonTracker:
    def __init__(self, settings):
        engine = project_path(settings["engine"])
        if engine.exists():
            weights, self.image_size = engine, settings["engine_image_size"]
        else:
            weights, self.image_size = project_path(settings["weights"]), settings["image_size"]
            weights.parent.mkdir(parents=True, exist_ok=True)
        print(f"Person model: {weights.name}")
        self.model = YOLO(str(weights), task="pose")
        self.settings = settings
        self.inference_ms = 0.0

    def update(self, frame):
        """Find people in one frame and match them to people seen before."""
        # persist=True keeps the tracker's memory between calls. No "conf" here on
        # purpose: ByteTrack needs the low-confidence boxes too.
        result = self.model.track(
            frame,
            persist=True,
            tracker=self.settings["tracker"],
            device=self.settings["device"],
            imgsz=self.image_size,
            classes=[0],  # person
            verbose=False,
        )[0]
        self.inference_ms = result.speed["inference"]

        if result.boxes.id is None:  # nobody is being tracked in this frame
            return []

        ids = result.boxes.id.int().tolist()
        boxes = result.boxes.xyxy.cpu().numpy()
        confidences = result.boxes.conf.tolist()
        keypoints = result.keypoints.data.cpu().numpy()
        return [Person(*values) for values in zip(ids, boxes, confidences, keypoints)]
