"""
One-time migration: converts old db.pkl (single-embedding) to db.json (multi-embedding).
Run once: python migrate_db.py
"""

import pickle
import json
import os
import sys
import numpy as np  # type: ignore

from config import LEGACY_DB_PATH, DB_PATH  # type: ignore


def migrate():
    if not os.path.exists(LEGACY_DB_PATH):
        print(f"❌ Legacy database '{LEGACY_DB_PATH}' not found. Nothing to migrate.")
        return False

    if os.path.exists(DB_PATH):
        print(f"⚠️  '{DB_PATH}' already exists. Skipping migration to avoid overwrite.")
        print(f"   Delete '{DB_PATH}' first if you want to re-migrate.")
        return False

    try:
        with open(LEGACY_DB_PATH, "rb") as f:
            old_db = pickle.load(f)

        new_db = {}
        for name, embedding in old_db.items():
            # Convert single embedding to list-of-embeddings format
            if isinstance(embedding, np.ndarray):
                emb = embedding.tolist()
            elif isinstance(embedding, list) and len(embedding) > 0:
                # Check if it's already a list of embeddings
                if isinstance(embedding[0], (list, np.ndarray)):
                    emb = [e.tolist() if isinstance(e, np.ndarray) else e for e in embedding]
                else:
                    emb = embedding
            else:
                emb = embedding

            # Wrap single embedding in a list
            if isinstance(emb, list) and len(emb) > 0 and not isinstance(emb[0], list):
                new_db[name] = [emb]
            else:
                new_db[name] = emb

        with open(DB_PATH, "w") as f:
            json.dump(new_db, f, indent=2)

        print(f"✅ Migrated {len(new_db)} person(s) from '{LEGACY_DB_PATH}' → '{DB_PATH}'")
        for name, embs in new_db.items():
            print(f"   • {name}: {len(embs)} embedding(s)")

        return True

    except Exception as e:
        print(f"❌ Migration failed: {e}")
        return False


if __name__ == "__main__":
    migrate()
