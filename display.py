"""
Display rendering module for Smart Surveillance.
Handles bounding boxes, labels, FPS counter, and status overlay.
"""

import cv2  # type: ignore
import time
from collections import deque

from config import KNOWN_COLOR, UNKNOWN_COLOR, INFO_COLOR, FPS_COLOR, UNKNOWN_LABEL  # type: ignore


class Display:
    """Renders detection results onto frames with smooth FPS tracking."""

    def __init__(self):
        self._fps_times = deque(maxlen=30)
        self._window_name = "Smart Surveillance"

    def draw_results(self, frame, detections):
        """
        Draw bounding boxes and labels for all detections.

        Args:
            frame: BGR image (modified in-place)
            detections: list of dict with keys:
                - 'name': str
                - 'score': float
                - 'facial_area': dict with x, y, w, h
        """
        for det in detections:
            name = det["name"]
            score = det["score"]
            area = det["facial_area"]

            x, y, w, h = area["x"], area["y"], area["w"], area["h"]

            is_known = name != UNKNOWN_LABEL
            color = KNOWN_COLOR if is_known else UNKNOWN_COLOR

            # Bounding box
            cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)

            # Label background for readability
            label = f"{name} ({score:.2f})" if is_known else f"Unknown ({score:.2f})"
            (label_w, label_h), baseline = cv2.getTextSize(
                label, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2
            )
            cv2.rectangle(
                frame,
                (x, y - label_h - baseline - 8),
                (x + label_w + 4, y),
                color,
                cv2.FILLED,
            )
            cv2.putText(
                frame, label, (x + 2, y - 6),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 2
            )

            # Alert indicator for known faces
            if is_known:
                cv2.putText(
                    frame, "ALERT", (x, y + h + 20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, KNOWN_COLOR, 2
                )

    def draw_fps(self, frame):
        """Draw FPS counter in the top-right corner."""
        self._fps_times.append(time.time())

        if len(self._fps_times) >= 2:
            elapsed = self._fps_times[-1] - self._fps_times[0]
            fps = len(self._fps_times) / elapsed if elapsed > 0 else 0
            fps_text = f"FPS: {fps:.1f}"
        else:
            fps_text = "FPS: --"

        h, w = frame.shape[:2]
        (tw, th), _ = cv2.getTextSize(fps_text, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2)
        cv2.putText(
            frame, fps_text, (w - tw - 10, 30),
            cv2.FONT_HERSHEY_SIMPLEX, 0.7, FPS_COLOR, 2
        )

    def draw_status(self, frame, text):
        """Draw a status message (e.g., 'Processing...')."""
        cv2.putText(
            frame, text, (30, 50),
            cv2.FONT_HERSHEY_SIMPLEX, 1, INFO_COLOR, 2
        )

    def show(self, frame):
        """Display the frame in the window."""
        cv2.imshow(self._window_name, frame)

    def close(self):
        """Destroy all OpenCV windows."""
        cv2.destroyAllWindows()
