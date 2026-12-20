"""Open a webcam, video file or RTSP stream through one interface."""

import os
import threading
import time

import cv2

from .config import project_path

# Use TCP for RTSP: slightly more delay than UDP, but lost packets are resent,
# so frames do not arrive smeared or half gray.
os.environ.setdefault("OPENCV_FFMPEG_CAPTURE_OPTIONS", "rtsp_transport;tcp")

OPEN_TIMEOUT_MS = 10_000
STALL_TIMEOUT_S = 15
MAX_SIDE = 1280


def shrink(frame):
    """Make large frames smaller with good quality. 4K straight into the models is slower and
    made them miss aprons, because their own fast resizing skips most of the pixels."""
    scale = MAX_SIDE / max(frame.shape[:2])
    if scale >= 1:
        return frame
    return cv2.resize(frame, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)


class VideoSource:
    """Gives frames one at a time.

    Files are read in order, so no frame is missed. Live sources are read in a
    background thread that keeps only the newest frame. If the AI is slower
    than the camera, we skip old frames instead of falling behind real time.

    self.timestamp is when the last returned frame was captured, in seconds. For
    files it follows the video's own clock, so dwell times are right even if we
    process the file faster than real time.
    """

    def __init__(self, source):
        source = str(source)
        self.is_webcam = source.isdigit()
        self.is_stream = source.lower().startswith(("rtsp://", "http://", "https://"))
        self.is_live = self.is_webcam or self.is_stream
        self.source = source if self.is_live else str(project_path(source))

        self._capture = self._open()
        if not self._capture.isOpened():
            self._capture.release()
            raise ConnectionError(f"Cannot open video source: {source}")

        self.timestamp = time.time()

        if not self.is_live:
            self._file_start = self.timestamp
            self._file_fps = self._capture.get(cv2.CAP_PROP_FPS) or 30
            self._file_frames = 0
        else:
            self._frame = None
            self._running = True
            self._new_frame = threading.Condition()
            self._thread = threading.Thread(target=self._read_live, daemon=True)
            self._thread.start()

    def _open(self):
        if self.is_webcam:
            return cv2.VideoCapture(int(self.source))
        if self.is_stream:
            return cv2.VideoCapture(
                self.source,
                cv2.CAP_FFMPEG,
                [
                    cv2.CAP_PROP_OPEN_TIMEOUT_MSEC, OPEN_TIMEOUT_MS,
                    cv2.CAP_PROP_READ_TIMEOUT_MSEC, OPEN_TIMEOUT_MS,
                ],
            )
        return cv2.VideoCapture(self.source)

    def _read_live(self):
        """Background thread: keep the newest frame, reconnect if the camera drops."""
        while self._running:
            ok, frame = self._capture.read()
            if ok:
                with self._new_frame:
                    self._frame = (frame, time.time())
                    self._new_frame.notify()
            else:
                self._capture.release()
                time.sleep(1)
                if self._running:
                    self._capture = self._open()
        self._capture.release()

    def read(self):
        """Return the next frame, or None when a video file ends."""
        if not self.is_live:
            ok, frame = self._capture.read()
            if not ok:
                return None
            self.timestamp = self._file_start + self._file_frames / self._file_fps
            self._file_frames += 1
            return shrink(frame)

        with self._new_frame:
            arrived = self._new_frame.wait_for(
                lambda: self._frame is not None, timeout=STALL_TIMEOUT_S
            )
            if not arrived:
                raise ConnectionError(f"No video received for {STALL_TIMEOUT_S} seconds")
            frame, self.timestamp = self._frame
            self._frame = None  # never hand out the same frame twice
        return shrink(frame)

    def close(self):
        if self.is_live:
            self._running = False
            self._thread.join(timeout=3)
        else:
            self._capture.release()
