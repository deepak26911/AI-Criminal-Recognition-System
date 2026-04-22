"""
Threaded camera capture for non-blocking frame acquisition.
Decouples camera I/O from processing to maximize throughput.
"""

import cv2  # type: ignore
import threading
import logging
from typing import Optional, Tuple

import numpy as np  # type: ignore

from config import CAMERA_WIDTH, CAMERA_HEIGHT  # type: ignore

logger = logging.getLogger(__name__)


class Camera:
    """Thread-safe camera wrapper with non-blocking frame reads."""

    def __init__(self, source: int = 0, width: int = CAMERA_WIDTH, height: int = CAMERA_HEIGHT):
        self.source = source
        self.width = width
        self.height = height

        self.cap: Optional[cv2.VideoCapture] = None
        self.frame: Optional[np.ndarray] = None
        self.grabbed: bool = False
        self.running: bool = False
        self._lock = threading.Lock()
        self._thread: Optional[threading.Thread] = None

    def start(self) -> "Camera":
        """Open camera and start background capture thread."""
        self.cap = cv2.VideoCapture(self.source)

        if not self.cap.isOpened():
            raise RuntimeError(f"Cannot open camera source: {self.source}")

        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
        self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)  # Minimize latency

        self.grabbed, self.frame = self.cap.read()

        if not self.grabbed:
            raise RuntimeError("Failed to read initial frame from camera")

        self.running = True
        self._thread = threading.Thread(target=self._capture_loop, daemon=True)
        self._thread.start()

        logger.info(f"Camera started: {self.width}x{self.height} from source {self.source}")
        return self

    def _capture_loop(self) -> None:
        """Continuously grab frames in background."""
        while self.running:
            if self.cap is None:
                break
            grabbed, frame = self.cap.read()
            if grabbed:
                frame = cv2.resize(frame, (self.width, self.height))
                with self._lock:
                    self.grabbed = grabbed
                    self.frame = frame
            else:
                logger.warning("Frame grab failed")

    def read(self) -> Tuple[bool, Optional[np.ndarray]]:
        """Return the latest frame (non-blocking)."""
        with self._lock:
            return self.grabbed, self.frame.copy() if self.frame is not None else None

    def stop(self) -> None:
        """Stop capture thread and release camera."""
        self.running = False

        if self._thread is not None:
            self._thread.join(timeout=2.0)

        if self.cap is not None:
            self.cap.release()

        logger.info("Camera released")

    def __enter__(self) -> "Camera":
        return self.start()

    def __exit__(self, *args) -> None:
        self.stop()
