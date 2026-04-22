"""
Centralized configuration for Smart Surveillance System.
Tune all parameters here without touching any logic.
"""

# ─── Model Settings ──────────────────────────────────────────────
MODEL_NAME = "ArcFace"              # DeepFace model: ArcFace > Facenet > VGG-Face
EMBEDDING_DIM = 512                 # ArcFace output dimension
DETECTOR_BACKEND = "opencv"         # Options: opencv, ssd, mtcnn, retinaface
                                    # opencv = fastest, retinaface = most accurate

# ─── Recognition Thresholds ──────────────────────────────────────
RECOGNITION_THRESHOLD = 0.40        # Cosine similarity threshold for ArcFace (lower = more matches)
UNKNOWN_LABEL = "Unknown"

# ─── Performance Tuning ─────────────────────────────────────────
FRAME_SKIP = 3                      # Process every Nth frame (higher = faster, less accurate)
CAMERA_WIDTH = 640
CAMERA_HEIGHT = 480
SCORE_BUFFER_SIZE = 5               # Frames to average for score smoothing

# ─── Database ────────────────────────────────────────────────────
DB_PATH = "db.json"                 # Multi-embedding JSON database
LEGACY_DB_PATH = "db.pkl"           # Old pickle database (for migration)
EMBEDDINGS_PER_PERSON = 5           # Max embeddings stored per person

# ─── Display ─────────────────────────────────────────────────────
KNOWN_COLOR = (0, 255, 0)           # Green for recognized faces
UNKNOWN_COLOR = (0, 0, 255)         # Red for unknown faces
INFO_COLOR = (255, 255, 0)          # Yellow for info text
FPS_COLOR = (0, 255, 255)           # Cyan for FPS counter

# ─── Logging ─────────────────────────────────────────────────────
LOG_LEVEL = "INFO"                  # DEBUG, INFO, WARNING, ERROR
LOG_FILE = "surveillance.log"
