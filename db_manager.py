"""
CLI tool for managing the face recognition database.

Usage:
    python db_manager.py add "John"      # Capture face from camera and register
    python db_manager.py list            # List all registered persons
    python db_manager.py remove "John"   # Remove a person
"""

import sys
import cv2  # type: ignore
import time
import numpy as np  # type: ignore
import logging

from face_engine import extract_faces, warm_up  # type: ignore
from face_database import FaceDatabase  # type: ignore
from config import EMBEDDINGS_PER_PERSON, CAMERA_WIDTH, CAMERA_HEIGHT  # type: ignore

logging.basicConfig(level=logging.INFO, format="%(message)s")
logger = logging.getLogger(__name__)


def capture_embeddings(name, num_captures=EMBEDDINGS_PER_PERSON):
    """Capture multiple face embeddings from the camera."""
    print(f"\n📸 Capturing {num_captures} embeddings for '{name}'...")
    print("   Look at the camera. Move your head slightly between captures.")
    print("   Press 'c' to capture, 'q' to finish early.\n")

    warm_up()

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("❌ Cannot open camera")
        return []

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, CAMERA_WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, CAMERA_HEIGHT)

    embeddings = []

    while len(embeddings) < num_captures:
        ret, frame = cap.read()
        if not ret:
            print("❌ Camera read failed")
            break

        frame = cv2.resize(frame, (CAMERA_WIDTH, CAMERA_HEIGHT))

        # Show status
        status = f"Captured: {len(embeddings)}/{num_captures} | Press 'c' to capture, 'q' to quit"
        cv2.putText(frame, status, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)

        # Detect faces for preview
        faces = extract_faces(frame)
        for face in faces:
            area = face["facial_area"]
            x, y, w, h = area["x"], area["y"], area["w"], area["h"]
            cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)

        cv2.imshow(f"Registering: {name}", frame)

        key = cv2.waitKey(1) & 0xFF

        if key == ord('c'):
            if faces:
                emb = faces[0]["embedding"]  # Take the first (largest) face
                embeddings.append(emb)
                print(f"   ✅ Captured {len(embeddings)}/{num_captures}")
                time.sleep(0.5)  # Brief pause between captures
            else:
                print("   ⚠️  No face detected — try again")

        elif key == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()

    return embeddings


def cmd_add(name):
    """Add a person to the database."""
    db = FaceDatabase()
    embeddings = capture_embeddings(name)

    if not embeddings:
        print("❌ No embeddings captured. Person not added.")
        return

    db.add_person(name, embeddings)
    print(f"\n✅ '{name}' registered with {len(embeddings)} embedding(s)")


def cmd_list():
    """List all registered persons."""
    db = FaceDatabase()
    persons = db.list_persons()

    if not persons:
        print("📋 Database is empty")
        return

    print(f"\n📋 Registered Persons ({len(persons)}):")
    print("─" * 35)
    for name, count in sorted(persons.items()):
        print(f"   • {name:20s} [{count} embedding(s)]")
    print("─" * 35)


def cmd_remove(name):
    """Remove a person from the database."""
    db = FaceDatabase()
    if db.remove_person(name):
        print(f"✅ Removed '{name}'")
    else:
        print(f"❌ '{name}' not found in database")


def main():
    if len(sys.argv) < 2:
        print(__doc__)
        return

    command = sys.argv[1].lower()

    if command == "add":
        if len(sys.argv) < 3:
            print("Usage: python db_manager.py add \"PersonName\"")
            return
        cmd_add(sys.argv[2])

    elif command == "list":
        cmd_list()

    elif command == "remove":
        if len(sys.argv) < 3:
            print("Usage: python db_manager.py remove \"PersonName\"")
            return
        cmd_remove(sys.argv[2])

    else:
        print(f"Unknown command: {command}")
        print(__doc__)


if __name__ == "__main__":
    main()
