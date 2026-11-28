import os
from typing import Dict, Optional, Tuple
import numpy as np
from src.config import DATA_DIR, EMBEDDINGS_PATH, THRESHOLD


class FaceDatabase:
    """
    Manages storing, loading, and matching face embeddings.
    Embeddings are saved in .npz format.
    """

    def __init__(self, filepath: str = EMBEDDINGS_PATH):
        self.filepath = filepath
        os.makedirs(os.path.dirname(self.filepath), exist_ok=True)
        self.db: Dict[str, np.ndarray] = {}
        self.load()

    def load(self) -> Dict[str, np.ndarray]:
        """
        Load embeddings from the npz file into memory.
        """
        if os.path.exists(self.filepath):
            try:
                loaded = np.load(self.filepath)
                self.db = {key: loaded[key] for key in loaded.files}
            except Exception as e:
                print(f"[WARN] Could not load database from {self.filepath}: {e}")
                self.db = {}
        else:
            self.db = {}
        return self.db

    def save(self):
        """
        Save current in-memory embeddings to the npz file.
        """
        if self.db:
            np.savez(self.filepath, **self.db)
            print(f"[INFO] Saved {len(self.db)} person(s) to {self.filepath}")

    def add_person(self, name: str, embeddings: np.ndarray, overwrite: bool = True):
        """
        Add or update embeddings for a person.
        
        Args:
            name: Person identifier / name.
            embeddings: np.ndarray of shape (num_samples, 512) or (512,).
            overwrite: If True, replace existing samples for this person. If False, append.
        """
        embeddings = np.atleast_2d(embeddings)
        # Ensure L2 normalization
        norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        embeddings = embeddings / norms

        if name in self.db and not overwrite:
            # Append new samples to existing samples
            self.db[name] = np.vstack([self.db[name], embeddings])
            print(f"[INFO] Appended {len(embeddings)} sample(s) for '{name}'. Total: {len(self.db[name])}")
        else:
            self.db[name] = embeddings
            print(f"[INFO] Registered/Updated '{name}' with {len(embeddings)} sample(s).")

        self.save()

    def clear(self):
        """Clear all entries in the database."""
        self.db = {}
        if os.path.exists(self.filepath):
            os.remove(self.filepath)
        print(f"[INFO] Cleared database at {self.filepath}")

    def get_registered_names(self):
        """Return list of all registered names."""
        return list(self.db.keys())

    @staticmethod
    def compute_cosine_similarity(vec1: np.ndarray, vec2: np.ndarray) -> float:
        """
        Calculate cosine similarity between two 1D or 2D embedding vectors:
        sim(u, v) = (u . v) / (||u|| * ||v||)
        """
        norm1 = np.linalg.norm(vec1)
        norm2 = np.linalg.norm(vec2)
        if norm1 == 0 or norm2 == 0:
            return 0.0
        return float(np.dot(vec1, vec2) / (norm1 * norm2))

    def match(self, query_embedding: np.ndarray, threshold: float = THRESHOLD) -> Tuple[str, float, bool]:
        """
        Compare query embedding against all registered embeddings.
        
        Args:
            query_embedding: np.ndarray of shape (512,) or (1, 512).
            threshold: Cosine similarity cutoff (default 0.7).
            
        Returns:
            Tuple of (label, best_similarity, is_matched)
            - label: matched name if similarity > threshold, else "Unknown"
            - best_similarity: highest cosine similarity score
            - is_matched: True if best_similarity > threshold, else False
        """
        query_embedding = query_embedding.flatten()
        query_norm = np.linalg.norm(query_embedding)
        if query_norm > 0:
            query_embedding = query_embedding / query_norm

        if not self.db:
            return "Unknown", 0.0, False

        best_score = -1.0
        best_name = "Unknown"

        for name, registered_samples in self.db.items():
            # registered_samples shape: (K, 512)
            # Dot product with all samples of this person
            sims = np.dot(registered_samples, query_embedding)
            max_sim_for_person = float(np.max(sims))

            if max_sim_for_person > best_score:
                best_score = max_sim_for_person
                best_name = name

        # Strict rule: similarity > threshold is Matched, <= threshold is Unknown
        is_matched = best_score > threshold
        display_label = best_name if is_matched else "Unknown"

        return display_label, best_score, is_matched
