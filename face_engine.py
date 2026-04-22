"""
Face detection and embedding extraction engine.
Uses DeepFace with ArcFace for high-accuracy embeddings.
"""

import numpy as np  # type: ignore
import logging
from deepface import DeepFace  # type: ignore

from config import MODEL_NAME, DETECTOR_BACKEND  # type: ignore

logger = logging.getLogger(__name__)

# Flag to track if model has been warmed up
_model_loaded = False


def warm_up():
    """
    Pre-load the model so the first real frame doesn't stall.
    Call this once at startup.
    """
    global _model_loaded
    if _model_loaded:
        return

    logger.info(f"Warming up {MODEL_NAME} model (this may take a moment)...")
    try:
        # Build a dummy image to trigger model download and compilation
        dummy = np.zeros((160, 160, 3), dtype=np.uint8)
        DeepFace.represent(
            dummy,
            model_name=MODEL_NAME,
            detector_backend="skip",  # Skip detection on dummy
            enforce_detection=False,
        )
        _model_loaded = True
        logger.info(f"{MODEL_NAME} model loaded successfully")
    except Exception as e:
        logger.warning(f"Model warm-up encountered an issue (will retry on first frame): {e}")


def extract_faces(frame):
    """
    Detect faces and compute normalized embeddings from a BGR frame.

    Returns:
        list of dict, each with:
            - 'embedding': np.ndarray (L2-normalized)
            - 'facial_area': dict with x, y, w, h
            - 'confidence': float (detection confidence)
    """
    try:
        results = DeepFace.represent(
            frame,
            model_name=MODEL_NAME,
            detector_backend=DETECTOR_BACKEND,
            enforce_detection=False,
        )

        faces = []
        for res in results:
            emb = np.array(res["embedding"], dtype=np.float32)

            # L2 normalize for consistent cosine similarity
            norm = np.linalg.norm(emb)
            if norm > 0:
                emb = emb / norm

            face_data = {
                "embedding": emb,
                "facial_area": res["facial_area"],
                "confidence": res.get("face_confidence", 0.0),
            }
            faces.append(face_data)

        return faces

    except Exception as e:
        logger.debug(f"Face extraction failed: {e}")
        return []
