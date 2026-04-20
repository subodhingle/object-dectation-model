"""
Face Database — Phase 4, Component 3
======================================
Stores 128-d face embeddings with identity labels.
Supports:
  - add(name, embedding)       → register a new face
  - search(embedding)          → find closest identity + confidence
  - add_from_image(name, img)  → convenience: embed + store in one call
  - save() / load()            → persist to disk as .npz

Storage format: numpy .npz (no pickle, portable, fast)
  embeddings.npz:
    embeddings : float32 (N, 128)
    names      : str array (N,)

Matching:
  Cosine similarity on L2-normalised vectors.
  similarity = dot(a, b)  (both unit vectors → range [-1, 1])
  confidence = (similarity + 1) / 2 * 100  → [0, 100]%
  Unknown threshold: similarity < MATCH_THRESHOLD → "Unknown"
"""
import os
import numpy as np
from typing import Optional, Tuple, List


# ── Tunable thresholds ────────────────────────────────────────────────────────
# ArcFace cosine similarity ranges:
#   Same person, same session  : ~0.6–0.9
#   Same person, different day : ~0.4–0.7
#   Different people           : ~0.0–0.3  (rarely above 0.35)
MATCH_THRESHOLD   = 0.30   # cosine similarity; below = "Unknown"
                            # 0.30 = good balance (strict enough, not too tight)
                            # raise to 0.40 if too many false "Unknown"
                            # lower to 0.25 if false positives occur
MAX_EMBEDDINGS    = 20     # max stored embeddings per identity (keeps freshest)
EMB_DIM           = 512    # ArcFace embedding dimension


class FaceDatabase:
    """
    In-memory face identity store with disk persistence.
    Thread-safe for reads; caller must serialise writes if needed.
    """

    def __init__(self, db_path: str = "data/known_faces/face_db.npz"):
        self.db_path   = db_path
        self._embeddings: np.ndarray = np.empty((0, EMB_DIM), dtype=np.float32)
        self._names:      List[str]  = []
        self._load()

    # ── Persistence ───────────────────────────────────────────────────────────
    def _load(self):
        if os.path.exists(self.db_path):
            try:
                data = np.load(self.db_path, allow_pickle=True)
                loaded_emb = data["embeddings"].astype(np.float32)
                loaded_names = list(data["names"])

                # ── Dimension mismatch guard ──────────────────────────────────
                # Old database used 128-d MobileNetV2 embeddings.
                # New database uses 512-d ArcFace embeddings.
                # They are INCOMPATIBLE — old embeddings must be discarded.
                if loaded_emb.shape[1] != EMB_DIM:
                    print(f"[FaceDatabase] ⚠ Embedding dimension mismatch: "
                          f"database has {loaded_emb.shape[1]}-d, "
                          f"current model produces {EMB_DIM}-d.")
                    print(f"[FaceDatabase] Old database discarded — "
                          f"please re-enroll faces with: "
                          f"python utils/enroll_face.py --name NAME --webcam")
                    # Backup the old file
                    backup = self.db_path.replace(".npz", "_old_128d.npz")
                    import shutil
                    shutil.copy(self.db_path, backup)
                    print(f"[FaceDatabase] Old database backed up to: {backup}")
                    return

                self._embeddings = loaded_emb
                self._names      = loaded_names
                print(f"[FaceDatabase] Loaded {len(self._names)} embeddings "
                      f"({len(set(self._names))} identities) from {self.db_path}")
            except Exception as e:
                print(f"[FaceDatabase] Load failed: {e} — starting fresh")
        else:
            print(f"[FaceDatabase] No database at {self.db_path} — starting fresh")

    def save(self):
        """Persist current database to disk."""
        os.makedirs(os.path.dirname(self.db_path), exist_ok=True)
        np.savez(
            self.db_path,
            embeddings=self._embeddings,
            names=np.array(self._names, dtype=object),
        )
        print(f"[FaceDatabase] Saved {len(self._names)} embeddings to {self.db_path}")

    # ── Add ───────────────────────────────────────────────────────────────────
    def add(self, name: str, embedding: np.ndarray, auto_save: bool = True):
        """
        Register a face embedding under an identity name.

        Args:
            name      : identity label (e.g. "Atharva")
            embedding : 128-d L2-normalised float32 vector
            auto_save : write to disk immediately (default True)
        """
        emb = np.array(embedding, dtype=np.float32).reshape(1, EMB_DIM)

        # Enforce per-identity cap — remove oldest if over limit
        idxs = [i for i, n in enumerate(self._names) if n == name]
        if len(idxs) >= MAX_EMBEDDINGS:
            # Remove oldest (lowest index)
            remove = idxs[0]
            self._embeddings = np.delete(self._embeddings, remove, axis=0)
            self._names.pop(remove)

        self._embeddings = np.vstack([self._embeddings, emb]) if len(self._embeddings) else emb
        self._names.append(name)

        if auto_save:
            self.save()
        print(f"[FaceDatabase] Added embedding for '{name}' "
              f"(total: {len(set(self._names))} identities, {len(self._names)} embeddings)")

    def add_from_image(self, name: str, face_bgr: np.ndarray,
                       embedder, auto_save: bool = True) -> bool:
        """
        Convenience: embed a face image and store it.

        Args:
            name     : identity label
            face_bgr : BGR face crop
            embedder : FaceEmbedder instance
            auto_save: write to disk immediately

        Returns:
            True if face was found and stored, False otherwise
        """
        emb = embedder.embed(face_bgr)
        if emb is None:
            print(f"[FaceDatabase] Could not embed face for '{name}'")
            return False
        self.add(name, emb, auto_save=auto_save)
        return True

    # ── Search ────────────────────────────────────────────────────────────────
    def search(self, embedding: np.ndarray) -> Tuple[str, float]:
        """
        Find the closest identity to the given embedding.

        Args:
            embedding: 128-d L2-normalised float32 vector

        Returns:
            (identity_name, confidence_percent)
            identity_name = "Unknown" if below threshold
            confidence_percent in [0.0, 100.0]
        """
        if len(self._names) == 0:
            return "Unknown", 0.0

        emb = np.array(embedding, dtype=np.float32).reshape(EMB_DIM)

        # Cosine similarity = dot product (both L2-normalised)
        sims = self._embeddings @ emb   # shape (N,)

        # Per-identity: take max similarity across all embeddings for that identity
        identity_scores = {}
        for i, name in enumerate(self._names):
            s = float(sims[i])
            if name not in identity_scores or s > identity_scores[name]:
                identity_scores[name] = s

        best_name = max(identity_scores, key=identity_scores.get)
        best_sim  = identity_scores[best_name]

        if best_sim < MATCH_THRESHOLD:
            return "Unknown", self._sim_to_conf(best_sim)

        return best_name, self._sim_to_conf(best_sim)

    @staticmethod
    def _sim_to_conf(sim: float) -> float:
        """Map cosine similarity [-1,1] → confidence [0,100]%"""
        return round(max(0.0, min(100.0, (sim + 1.0) / 2.0 * 100.0)), 1)

    # ── Info ──────────────────────────────────────────────────────────────────
    @property
    def identity_count(self) -> int:
        return len(set(self._names))

    @property
    def embedding_count(self) -> int:
        return len(self._names)

    def list_identities(self) -> List[str]:
        return sorted(set(self._names))

    def remove_identity(self, name: str, auto_save: bool = True):
        """Remove all embeddings for a given identity."""
        idxs = [i for i, n in enumerate(self._names) if n == name]
        if not idxs:
            print(f"[FaceDatabase] Identity '{name}' not found")
            return
        self._embeddings = np.delete(self._embeddings, idxs, axis=0)
        self._names = [n for n in self._names if n != name]
        if auto_save:
            self.save()
        print(f"[FaceDatabase] Removed identity '{name}'")

    def __len__(self) -> int:
        return len(self._names)

    def __repr__(self) -> str:
        return (f"FaceDatabase({self.identity_count} identities, "
                f"{self.embedding_count} embeddings, path={self.db_path})")
