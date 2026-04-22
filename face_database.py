"""
Face embedding database with FAISS indexing for fast lookup.
Supports multi-embedding per person for better accuracy across poses/lighting.
"""

import json
import os
import logging
from typing import Dict, List, Optional, Tuple

import numpy as np  # type: ignore

from config import DB_PATH, RECOGNITION_THRESHOLD, UNKNOWN_LABEL, EMBEDDINGS_PER_PERSON  # type: ignore

logger = logging.getLogger(__name__)

# Try FAISS, fallback to brute-force if unavailable
try:
    import faiss  # type: ignore
    FAISS_AVAILABLE = True
    logger.info("FAISS available — using fast indexed search")
except ImportError:
    faiss = None
    FAISS_AVAILABLE = False
    logger.info("FAISS not installed — using brute-force cosine search (pip install faiss-cpu for speedup)")


class FaceDatabase:
    """
    Multi-embedding face database with optional FAISS indexing.

    DB format (db.json):
    {
        "John": [[0.1, 0.2, ...], [0.3, 0.4, ...]],
        "Jane": [[0.5, 0.6, ...]]
    }
    """

    def __init__(self, db_path: str = DB_PATH):
        self.db_path: str = db_path
        self.persons: Dict[str, List[np.ndarray]] = {}
        self._index = None
        self._index_labels: List[str] = []
        self._index_dim: int = 0
        self._emb_matrix: Optional[np.ndarray] = None

        self.load()

    def load(self) -> None:
        """Load database from JSON file and rebuild index."""
        if not os.path.exists(self.db_path):
            logger.warning(f"Database not found at {self.db_path}. Starting empty.")
            self.persons = {}
            self._build_index()
            return

        try:
            with open(self.db_path, "r") as f:
                raw = json.load(f)

            self.persons = {}
            for name, emb_list in raw.items():
                self.persons[name] = [
                    np.array(emb, dtype=np.float32) for emb in emb_list
                ]

            logger.info(f"Loaded {len(self.persons)} persons from {self.db_path}")
            self._build_index()

        except Exception as e:
            logger.error(f"Failed to load database: {e}")
            self.persons = {}
            self._build_index()

    def save(self) -> None:
        """Save database to JSON file."""
        try:
            raw = {}
            for name, emb_list in self.persons.items():
                raw[name] = [emb.tolist() for emb in emb_list]

            with open(self.db_path, "w") as f:
                json.dump(raw, f, indent=2)

            logger.info(f"Saved {len(self.persons)} persons to {self.db_path}")

        except Exception as e:
            logger.error(f"Failed to save database: {e}")

    def _build_index(self) -> None:
        """Build or rebuild FAISS index from current embeddings."""
        all_embs: List[np.ndarray] = []
        self._index_labels = []

        for name, emb_list in self.persons.items():
            for emb in emb_list:
                all_embs.append(emb)
                self._index_labels.append(name)

        if len(all_embs) == 0:
            self._index = None
            self._index_dim = 0
            return

        emb_matrix = np.stack(all_embs).astype(np.float32)
        self._index_dim = emb_matrix.shape[1]

        # Normalize for cosine similarity via inner product
        if FAISS_AVAILABLE and faiss is not None:
            faiss.normalize_L2(emb_matrix)
            self._index = faiss.IndexFlatIP(self._index_dim)
            self._index.add(emb_matrix)
            logger.debug(f"FAISS index built: {len(all_embs)} vectors, dim={self._index_dim}")
        else:
            # Store normalized matrix for brute-force
            norms = np.linalg.norm(emb_matrix, axis=1, keepdims=True)
            norms[norms == 0] = 1
            self._emb_matrix = emb_matrix / norms
            logger.debug(f"Brute-force index built: {len(all_embs)} vectors, dim={self._index_dim}")

    def search(self, embedding: np.ndarray, threshold: float = RECOGNITION_THRESHOLD) -> Tuple[str, float]:
        """
        Find the best matching person for an embedding.

        Args:
            embedding: np.ndarray, L2-normalized face embedding
            threshold: minimum similarity to consider a match

        Returns:
            (person_name, similarity_score) or (UNKNOWN_LABEL, best_score)
        """
        if len(self._index_labels) == 0:
            return UNKNOWN_LABEL, 0.0

        query = embedding.reshape(1, -1).astype(np.float32)
        query_dim = query.shape[1]

        # Handle dimension mismatch (e.g., old FaceNet 128-dim vs new ArcFace 512-dim)
        if self._index_dim > 0 and query_dim != self._index_dim:
            logger.warning(
                f"Embedding dimension mismatch: query={query_dim}, index={self._index_dim}. "
                f"Old embeddings are incompatible with current model. "
                f"Re-register faces with: python db_manager.py add \"Name\""
            )
            return UNKNOWN_LABEL, 0.0

        if FAISS_AVAILABLE and faiss is not None and self._index is not None:
            faiss.normalize_L2(query)
            scores, indices = self._index.search(query, min(10, len(self._index_labels)))

            # Aggregate by person — take max score per person
            person_scores: Dict[str, float] = {}
            for score, idx in zip(scores[0], indices[0]):
                if idx < 0:
                    continue
                name = self._index_labels[idx]
                if name not in person_scores or score > person_scores[name]:
                    person_scores[name] = float(score)
        else:
            # Brute-force cosine similarity
            norm = np.linalg.norm(query)
            if norm > 0:
                query = query / norm
            if self._emb_matrix is None:
                return UNKNOWN_LABEL, 0.0
            sims = (self._emb_matrix @ query.T).flatten()

            person_scores = {}
            for i, score in enumerate(sims):
                name = self._index_labels[i]
                if name not in person_scores or score > person_scores[name]:
                    person_scores[name] = float(score)

        if not person_scores:
            return UNKNOWN_LABEL, 0.0

        best_person = max(person_scores, key=lambda k: person_scores[k])
        best_score = person_scores[best_person]

        if best_score >= threshold:
            return best_person, best_score
        else:
            return UNKNOWN_LABEL, best_score

    def add_person(self, name: str, embeddings: List[np.ndarray]) -> None:
        """
        Add or update a person with new embeddings.

        Args:
            name: person's name
            embeddings: list of np.ndarray embeddings
        """
        if name in self.persons:
            existing = self.persons[name]
            combined = existing + embeddings
            # Keep only the most recent N embeddings
            self.persons[name] = combined[-EMBEDDINGS_PER_PERSON:]
        else:
            self.persons[name] = embeddings[-EMBEDDINGS_PER_PERSON:]

        self._build_index()
        self.save()
        logger.info(f"Added/updated '{name}' with {len(embeddings)} embeddings "
                     f"(total: {len(self.persons[name])})")

    def remove_person(self, name: str) -> bool:
        """Remove a person from the database."""
        if name in self.persons:
            del self.persons[name]
            self._build_index()
            self.save()
            logger.info(f"Removed '{name}' from database")
            return True
        else:
            logger.warning(f"Person '{name}' not found in database")
            return False

    def list_persons(self) -> Dict[str, int]:
        """Return dict of person names and their embedding counts."""
        return {name: len(embs) for name, embs in self.persons.items()}
