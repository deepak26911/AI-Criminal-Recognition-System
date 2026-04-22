"""
Smart Surveillance System — Real-time Face Recognition
Main entry point: orchestrates camera, face engine, database, and display.

Improvements over v1:
  • ArcFace model (higher accuracy)
  • Threaded camera capture (no frame-wait blocking)
  • Frame skipping (process every Nth frame)
  • FAISS-indexed search (O(1) lookup)
  • Multi-embedding per person
  • Score smoothing with larger buffer
  • Structured logging & signal handling
"""

import cv2  # type: ignore
import signal
import sys
import logging
import numpy as np  # type: ignore
from collections import deque

from config import (  # type: ignore
    FRAME_SKIP, SCORE_BUFFER_SIZE, RECOGNITION_THRESHOLD,
    LOG_LEVEL, LOG_FILE, UNKNOWN_LABEL
)
from camera import Camera  # type: ignore
from face_engine import extract_faces, warm_up  # type: ignore
from face_database import FaceDatabase  # type: ignore
from display import Display  # type: ignore

# ─── Logging Setup ────────────────────────────────────────────────
logging.basicConfig(
    level=getattr(logging, LOG_LEVEL, logging.INFO),
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    handlers=[
        logging.StreamHandler(sys.stdout),
        logging.FileHandler(LOG_FILE, mode="a", encoding="utf-8"),
    ],
)
logger = logging.getLogger("surveillance")

# ─── Graceful Shutdown ────────────────────────────────────────────
_shutdown_requested = False


def _signal_handler(sig, frame):
    global _shutdown_requested
    _shutdown_requested = True
    logger.info("Shutdown signal received")


signal.signal(signal.SIGINT, _signal_handler)
signal.signal(signal.SIGTERM, _signal_handler)


def main():
    global _shutdown_requested

    logger.info("=" * 50)
    logger.info("Smart Surveillance System starting...")
    logger.info("=" * 50)

    # Initialize components
    display = Display()
    db = FaceDatabase()

    persons = db.list_persons()
    if persons:
        logger.info(f"Database loaded: {len(persons)} person(s)")
        for name, count in persons.items():
            logger.info(f"  • {name}: {count} embedding(s)")
    else:
        logger.warning("Database is empty — no faces will be recognized")
        logger.info("Use 'python db_manager.py add \"Name\"' to register faces")

    # Warm up the model (avoids stall on first frame)
    warm_up()

    # Start threaded camera
    camera = Camera()
    try:
        camera.start()
    except RuntimeError as e:
        logger.error(f"Camera failed: {e}")
        return

    logger.info(f"Processing every {FRAME_SKIP} frame(s) | Threshold: {RECOGNITION_THRESHOLD}")
    logger.info("Press 'q' or ESC to exit")

    # ─── Main Loop ────────────────────────────────────────────────
    frame_count = 0
    last_detections = []               # Cache results between processed frames
    scores_buffer = deque(maxlen=SCORE_BUFFER_SIZE)

    try:
        while not _shutdown_requested:
            grabbed, frame = camera.read()

            if not grabbed or frame is None:
                logger.warning("No frame available")
                continue

            frame_count += 1

            # Process only every Nth frame
            if frame_count % FRAME_SKIP == 0:
                faces = extract_faces(frame)

                detections = []
                for face in faces:
                    name, score = db.search(face["embedding"])

                    scores_buffer.append(score)
                    avg_score = float(np.mean(scores_buffer))

                    # Use smoothed score for decision
                    if avg_score >= RECOGNITION_THRESHOLD:
                        final_name = name
                    else:
                        final_name = UNKNOWN_LABEL

                    detections.append({
                        "name": final_name,
                        "score": avg_score,
                        "facial_area": face["facial_area"],
                    })

                last_detections = detections

            # Draw results (using cached detections for skipped frames)
            display.draw_results(frame, last_detections)
            display.draw_fps(frame)
            display.show(frame)

            # Exit keys
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q') or key == 27:
                logger.info("Exit key pressed")
                break

    except Exception as e:
        logger.error(f"Unexpected error in main loop: {e}", exc_info=True)

    finally:
        # Clean shutdown
        camera.stop()
        display.close()
        logger.info("Smart Surveillance System stopped")


if __name__ == "__main__":
    main()