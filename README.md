# 🎯 AI Criminal Detection System — Real-Time Face Recognition

A production-grade, AI-powered criminal detection and face recognition system built with Python. It uses the **ArcFace** deep learning model for high-accuracy face embeddings, **FAISS** for blazing-fast similarity search, and a modular architecture designed for scalability and maintainability.

---

## 📋 Table of Contents

- [Features](#-features)
- [Architecture](#-architecture)
- [Project Structure](#-project-structure)
- [File Descriptions](#-file-descriptions)
- [Tech Stack](#-tech-stack)
- [Installation](#-installation)
- [Usage](#-usage)
- [Configuration](#-configuration)
- [How It Works](#-how-it-works)
- [Database Format](#-database-format)

---

## ✨ Features

| Feature | Description |
|---|---|
| **ArcFace Model** | State-of-the-art face recognition model producing 512-dimensional embeddings for superior accuracy |
| **FAISS Indexing** | Facebook AI Similarity Search for O(1) nearest-neighbor lookup, with brute-force fallback |
| **Multi-Embedding Database** | Stores multiple embeddings per person to handle variations in pose, lighting, and expression |
| **Threaded Camera Capture** | Decouples camera I/O from processing using a background thread to maximize FPS |
| **Frame Skipping** | Processes every Nth frame to balance speed and accuracy |
| **Score Smoothing** | Averages recognition scores over a rolling buffer to reduce flicker/false positives |
| **Graceful Shutdown** | Handles SIGINT/SIGTERM signals for clean resource release |
| **Structured Logging** | All events logged to console and `surveillance.log` with timestamps and severity levels |
| **CLI Database Manager** | Register, list, and remove faces from the command line |
| **Legacy DB Migration** | One-click migration from old pickle-based databases to the new JSON format |

---

## 🏗 Architecture

```
┌──────────────┐     ┌───────────────┐     ┌─────────────────┐
│   Camera     │────▶│  Face Engine  │────▶│  Face Database  │
│  (Threaded)  │     │  (ArcFace)    │     │  (FAISS Index)  │
└──────────────┘     └───────────────┘     └─────────────────┘
       │                    │                       │
       │                    ▼                       │
       │            ┌──────────────┐                │
       └───────────▶│   Display    │◀───────────────┘
                    │  (OpenCV UI) │
                    └──────────────┘
                           ▲
                           │
                    ┌──────────────┐
                    │    Main      │  ◀── Orchestrator
                    │  (main.py)   │
                    └──────────────┘
```

---

## 📁 Project Structure

```
final_year_project/
├── main.py              # Application entry point & main loop
├── config.py            # Centralized configuration (all tunable parameters)
├── camera.py            # Threaded camera capture module
├── face_engine.py       # Face detection & ArcFace embedding extraction
├── face_database.py     # Face database with FAISS indexing & search
├── db_manager.py        # CLI tool to add/remove/list registered faces
├── migrate_db.py        # One-time migration script (db.pkl → db.json)
├── display.py           # OpenCV rendering (bounding boxes, labels, FPS)
├── db.json              # Face embedding database (512-dim vectors)
├── requirements.txt     # Python dependencies
├── surveillance.log     # Runtime log file (auto-generated)
├── pyrightconfig.json   # Python type-checker configuration
└── README.md            # This file
```

---

## 📄 File Descriptions

### `main.py` — Application Entry Point
The orchestrator that ties all modules together. It:
- Initializes logging, camera, face engine, database, and display
- Runs the main processing loop with frame skipping
- Detects faces, searches the database, and smooths recognition scores
- Handles graceful shutdown via signal handlers (Ctrl+C / SIGTERM)
- Displays results with bounding boxes, labels, and FPS counter

**Run with:** `python main.py`

---

### `config.py` — Centralized Configuration
A single file containing **all tunable parameters** so you never need to edit logic code:

| Parameter | Default | Description |
|---|---|---|
| `MODEL_NAME` | `"ArcFace"` | DeepFace recognition model |
| `EMBEDDING_DIM` | `512` | ArcFace embedding vector dimension |
| `DETECTOR_BACKEND` | `"opencv"` | Face detector (opencv/ssd/mtcnn/retinaface) |
| `RECOGNITION_THRESHOLD` | `0.40` | Minimum cosine similarity for a match |
| `FRAME_SKIP` | `3` | Process every Nth frame |
| `CAMERA_WIDTH` / `CAMERA_HEIGHT` | `640` / `480` | Camera resolution |
| `SCORE_BUFFER_SIZE` | `5` | Rolling buffer size for score smoothing |
| `EMBEDDINGS_PER_PERSON` | `5` | Max embeddings stored per person |
| `DB_PATH` | `"db.json"` | Path to the face database |
| `LOG_LEVEL` | `"INFO"` | Logging verbosity |

---

### `camera.py` — Threaded Camera Capture
A thread-safe camera wrapper that **decouples frame grabbing from processing**:
- Runs a background thread that continuously reads frames from the webcam
- The main thread can call `read()` at any time to get the latest frame (non-blocking)
- Configures camera resolution and minimizes buffer latency (`CAP_PROP_BUFFERSIZE = 1`)
- Supports context manager usage (`with Camera() as cam:`)

**Key class:** `Camera`

---

### `face_engine.py` — Face Detection & Embedding Extraction
The AI core of the system:
- Uses **DeepFace** library with the **ArcFace** model for embedding extraction
- `warm_up()` — Pre-loads the model at startup to avoid first-frame stalls
- `extract_faces(frame)` — Detects all faces in a BGR frame and returns:
  - `embedding`: 512-dimensional, L2-normalized `np.ndarray`
  - `facial_area`: Bounding box (`x`, `y`, `w`, `h`)
  - `confidence`: Detection confidence score

---

### `face_database.py` — Face Database with FAISS Indexing
The recognition brain that stores and searches face embeddings:
- **Multi-embedding support** — Stores up to N embeddings per person for robustness
- **FAISS indexing** — Uses `IndexFlatIP` (inner product) on L2-normalized vectors for fast cosine similarity search
- **Brute-force fallback** — If FAISS is not installed, uses NumPy matrix multiplication
- **Dimension mismatch detection** — Warns if query embeddings don't match the database dimension
- **Aggregation** — When searching, aggregates scores across a person's multiple embeddings and takes the max

**Key class:** `FaceDatabase`
- `search(embedding)` → `(name, score)`
- `add_person(name, embeddings)` — Add/update a person
- `remove_person(name)` — Remove a person
- `list_persons()` — List all registered people

---

### `db_manager.py` — CLI Database Management Tool
A command-line utility for managing registered faces:

```bash
# Register a new person (captures 5 embeddings from webcam)
python db_manager.py add "John"

# List all registered persons
python db_manager.py list

# Remove a person
python db_manager.py remove "John"
```

During registration:
- Opens the webcam with a live preview
- Press **`c`** to capture an embedding (move your head slightly between captures)
- Press **`q`** to finish early
- Stores up to `EMBEDDINGS_PER_PERSON` embeddings per person

---

### `migrate_db.py` — Legacy Database Migration
A one-time migration script to convert from the old format to the new one:
- **Source:** `db.pkl` (pickle, single embedding per person)
- **Target:** `db.json` (JSON, multi-embedding per person)
- Safely skips if `db.json` already exists (prevents accidental overwrite)
- Handles both single-embedding and multi-embedding legacy formats

**Run with:** `python migrate_db.py`

---

### `display.py` — Display & Rendering Module
Handles all visual output using OpenCV:
- `draw_results()` — Draws bounding boxes and name labels with color coding:
  - 🟢 **Green** — Recognized face (shows name + confidence score)
  - 🔴 **Red** — Unknown face
- `draw_fps()` — Renders a smooth FPS counter (30-frame rolling average) in the top-right corner
- `draw_status()` — Displays status messages on screen
- `show()` / `close()` — Window management

---

### `db.json` — Face Embedding Database
The JSON file storing all registered face embeddings:
- **Format:** `{ "PersonName": [[512 floats], [512 floats], ...] }`
- **Dimensions:** 512-dimensional vectors (ArcFace output)
- **Current entries:** 2 persons (`deepak`: 7 embeddings, `ayushmau`: 3 embeddings)

---

### `requirements.txt` — Python Dependencies

| Package | Version | Purpose |
|---|---|---|
| `opencv-python` | ≥ 4.8 | Camera capture, image processing, display |
| `deepface` | ≥ 0.0.89 | Face detection & ArcFace embedding extraction |
| `numpy` | ≥ 1.24 | Numerical operations, array handling |
| `scikit-learn` | ≥ 1.3 | Machine learning utilities |
| `faiss-cpu` | ≥ 1.7 | Fast approximate nearest neighbor search |

---

## 🛠 Tech Stack

| Component | Technology |
|---|---|
| **Language** | Python 3.10+ |
| **Face Recognition Model** | ArcFace (via DeepFace) |
| **Face Detection** | OpenCV DNN / MTCNN / RetinaFace (configurable) |
| **Similarity Search** | FAISS (Facebook AI Similarity Search) |
| **Camera Interface** | OpenCV VideoCapture |
| **Database** | JSON (multi-embedding format) |
| **Concurrency** | Python `threading` module |

---

## 🚀 Installation

### 1. Clone the Repository
```bash
git clone <repository-url>
cd final_year_project
```

### 2. Create a Virtual Environment (Recommended)
```bash
python -m venv venv
venv\Scripts\activate       # Windows
# source venv/bin/activate  # macOS/Linux
```

### 3. Install Dependencies
```bash
pip install -r requirements.txt
```

### 4. (Optional) Migrate Legacy Database
If you have an old `db.pkl` file:
```bash
python migrate_db.py
```

---

## 🎮 Usage

### Register Faces
```bash
python db_manager.py add "YourName"
```
- Look at the camera
- Press **`c`** to capture (do this 5 times with slight head movements)
- Press **`q`** to finish

### Start Surveillance
```bash
python main.py
```
- The system will display a live feed with face recognition
- Recognized faces are shown with green bounding boxes and names
- Unknown faces are shown with red bounding boxes
- Press **`q`** or **ESC** to exit

### Manage Database
```bash
python db_manager.py list       # See all registered people
python db_manager.py remove "Name"  # Remove someone
```

---

## ⚙ Configuration

All settings are in `config.py`. Common adjustments:

| What to Change | Parameter | Tip |
|---|---|---|
| Recognition accuracy | `RECOGNITION_THRESHOLD` | Lower = more lenient, Higher = stricter |
| Processing speed | `FRAME_SKIP` | Higher = faster but less responsive |
| Detection quality | `DETECTOR_BACKEND` | `retinaface` = best accuracy, `opencv` = fastest |
| Camera resolution | `CAMERA_WIDTH/HEIGHT` | Lower = faster processing |
| Score stability | `SCORE_BUFFER_SIZE` | Higher = smoother but slower to react |

---

## 🔬 How It Works

1. **Frame Capture** — The `Camera` module continuously grabs frames in a background thread
2. **Frame Skipping** — Only every Nth frame is processed (configurable via `FRAME_SKIP`)
3. **Face Detection** — DeepFace detects faces using the configured backend (OpenCV by default)
4. **Embedding Extraction** — ArcFace generates a 512-dimensional embedding for each detected face
5. **L2 Normalization** — Embeddings are normalized so cosine similarity = inner product
6. **FAISS Search** — The normalized embedding is queried against the FAISS index
7. **Score Aggregation** — For each person, the maximum score across their stored embeddings is taken
8. **Score Smoothing** — A rolling average over the last N frames reduces recognition flicker
9. **Thresholding** — If the smoothed score ≥ threshold, the face is labeled; otherwise it's "Unknown"
10. **Display** — Results are rendered with color-coded bounding boxes, name labels, and FPS counter

---

## 📊 Database Format

### `db.json` Structure
```json
{
  "PersonName": [
    [0.123, -0.456, 0.789, ...],   // Embedding 1 (512 floats)
    [0.234, -0.567, 0.891, ...],   // Embedding 2 (512 floats)
    ...
  ]
}
```

- Each person has an array of embedding arrays
- Each embedding is a **512-dimensional** float vector (ArcFace output)
- Multiple embeddings per person improve robustness across different angles and lighting conditions

---

## 📝 License

This project was developed as a **Final Year Project**.

---

> **Built with ❤️ using ArcFace, FAISS, and OpenCV**
