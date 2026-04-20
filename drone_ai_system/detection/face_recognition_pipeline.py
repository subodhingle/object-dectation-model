"""
Face Recognition Pipeline — Lag-Free Async Version
====================================================
Key design: face recognition runs in its OWN dedicated background thread.
The detection worker (YOLO) NEVER waits for face recognition.

Architecture:
  Detection Worker Thread  →  pushes (frame_crop, track_id) to queue
  Face Recog Thread        →  pulls from queue, runs ArcFace, updates result dict
  Main Loop                →  reads result dict (always instant, no blocking)

Performance optimisations:
  1. Dedicated thread      — YOLO never blocked by face recog
  2. Queue size = 1        — always processes freshest frame, drops stale ones
  3. Frame skip = 10       — face recog runs every 10 frames per track
  4. Cache TTL = 6s        — identity held for 6 seconds without re-processing
  5. Bbox dedup            — skip if person hasn't moved 20px
  6. Min crop 50x100       — skip tiny/distant persons
  7. Crop downscale        — resize person crop to max 320px before face detect
  8. Face detect on top    — only top 60% of person crop (face is in upper body)
  9. Single face per frame — only process one person per face-recog cycle
  10. No copy on cache hit — zero allocation on 90% of frames
"""
import cv2
import time
import threading
import queue
import numpy as np
from typing import List, Dict, Optional

from detection.face_detector import FaceDetectorCV
from detection.face_embedder import FaceEmbedder
from detection.face_database import FaceDatabase

# ── Person class IDs (VisDrone + COCO) ───────────────────────────────────────
PERSON_CLASS_IDS      = {0, 1}

# ── Performance knobs ─────────────────────────────────────────────────────────
PERSON_CONF_THRESHOLD = 0.40   # min YOLO confidence to attempt face recog
FACE_RECOG_EVERY_N    = 10     # process every N frames per track (was 5)
CACHE_TTL             = 6.0    # seconds to hold cached identity (was 4)
MIN_CROP_W            = 50     # skip crops narrower than this (pixels)
MIN_CROP_H            = 100    # skip crops shorter than this (pixels)
BBOX_MOVE_THRESHOLD   = 20     # pixels total movement to trigger re-process
MAX_CROP_DIM          = 320    # downscale person crop to this before face detect
FACE_REGION_FRAC      = 0.60   # only use top 60% of person crop for face detect


class _IdentityCache:
    """Per-track identity cache with TTL. Zero-lock reads."""

    def __init__(self, ttl: float = CACHE_TTL):
        self._ttl   = ttl
        self._store: Dict[int, Dict] = {}

    def get(self, track_id: int) -> Optional[Dict]:
        entry = self._store.get(track_id)
        if entry and (time.monotonic() - entry['ts']) < self._ttl:
            return entry
        return None

    def set(self, track_id: int, identity: str, conf: float):
        self._store[track_id] = {
            'identity': identity,
            'conf':     conf,
            'ts':       time.monotonic(),
        }

    def evict(self, active_ids: set):
        dead = [k for k in self._store if k not in active_ids]
        for k in dead:
            del self._store[k]


class FaceRecognitionPipeline:
    """
    Async face recognition pipeline.
    Face recog runs in a dedicated background thread — YOLO is never blocked.
    """

    def __init__(self,
                 db_path: str  = "data/known_faces/face_db.npz",
                 device:  str  = "cpu",
                 enabled: bool = True):

        self.enabled = enabled

        # Models (shared read-only after init — thread-safe)
        self._face_det = FaceDetectorCV(confidence_threshold=0.45)
        self._embedder = FaceEmbedder(device=device)
        self._db       = FaceDatabase(db_path=db_path)

        # Identity cache — written by face thread, read by detection thread
        self._cache = _IdentityCache(ttl=CACHE_TTL)

        # Per-track counters and last bboxes
        self._frame_counters: Dict[int, int]   = {}
        self._last_bboxes:    Dict[int, tuple] = {}

        # ── Async face recog thread ───────────────────────────────────────────
        # Queue holds at most 1 job — always the freshest
        self._job_queue: queue.Queue = queue.Queue(maxsize=1)
        self._running = True
        self._face_thread = threading.Thread(
            target=self._face_worker,
            daemon=True,
            name="FaceRecog"
        )
        self._face_thread.start()

        print(f"[FaceRecogPipeline] Async ready — "
              f"{self._db.identity_count} identities, "
              f"detector={self._face_det.mode}, "
              f"skip={FACE_RECOG_EVERY_N} frames, "
              f"cache={CACHE_TTL}s")

    # ── Background face recognition thread ───────────────────────────────────
    def _face_worker(self):
        """
        Dedicated thread: pulls jobs from queue, runs face detect + embed + match.
        Never blocks the detection worker.
        """
        while self._running:
            try:
                job = self._job_queue.get(timeout=0.1)
            except queue.Empty:
                continue

            track_id, face_crop = job
            try:
                # Detect face in crop
                faces = self._face_det.detect(face_crop)
                if not faces:
                    continue

                # Largest face
                fx1, fy1, fx2, fy2 = max(
                    faces, key=lambda b: (b[2]-b[0]) * (b[3]-b[1]))
                face_img = face_crop[fy1:fy2, fx1:fx2]
                if face_img.size == 0:
                    continue

                # Embed + match
                emb = self._embedder.embed(face_img)
                if emb is None:
                    continue

                identity, conf = self._db.search(emb)
                self._cache.set(track_id, identity, conf)

            except Exception as e:
                pass  # never crash the face thread

    # ── Main entry point (called from detection worker) ───────────────────────
    def process(self, frame: np.ndarray, tracks: List[Dict]) -> List[Dict]:
        """
        Non-blocking: injects cached identities into tracks,
        and queues new face recog jobs for the background thread.

        Called every frame from the detection worker — must be fast.
        """
        if not self.enabled or frame is None:
            return tracks

        active_ids = {t['track_id'] for t in tracks}
        self._cache.evict(active_ids)

        for track in tracks:
            cls  = track.get('class', -1)
            conf = track.get('conf',   0.0)
            if cls not in PERSON_CLASS_IDS or conf < PERSON_CONF_THRESHOLD:
                continue

            tid  = track['track_id']
            bbox = track['bbox']

            # Always inject cached result first (zero cost)
            cached = self._cache.get(tid)
            if cached:
                _inject(track, cached['identity'], cached['conf'])

            # Decide whether to queue a new face recog job
            self._frame_counters[tid] = self._frame_counters.get(tid, 0) + 1
            if self._frame_counters[tid] % FACE_RECOG_EVERY_N != 0:
                continue  # not this frame

            if not self._bbox_moved(tid, bbox):
                continue  # person hasn't moved — cached result is still valid

            # Prepare crop for face recog thread
            crop = _prepare_crop(frame, bbox)
            if crop is None:
                continue

            # Push to queue — drop if queue full (face thread is busy)
            # This is the key: detection worker NEVER waits
            try:
                self._job_queue.put_nowait((tid, crop))
                self._last_bboxes[tid] = bbox
            except queue.Full:
                pass  # face thread busy — skip this frame, try next time

        return tracks

    # ── Helpers ───────────────────────────────────────────────────────────────
    def _bbox_moved(self, tid: int, bbox: tuple) -> bool:
        last = self._last_bboxes.get(tid)
        if last is None:
            return True
        dx = abs(bbox[0] - last[0]) + abs(bbox[2] - last[2])
        dy = abs(bbox[1] - last[1]) + abs(bbox[3] - last[3])
        return (dx + dy) > BBOX_MOVE_THRESHOLD

    # ── Database management ───────────────────────────────────────────────────
    def add_face(self, name: str, face_bgr: np.ndarray) -> bool:
        return self._db.add_from_image(name, face_bgr, self._embedder)

    def add_face_from_file(self, name: str, image_path: str) -> bool:
        img = cv2.imread(image_path)
        if img is None:
            return False
        faces = self._face_det.detect(img)
        if faces:
            fx1, fy1, fx2, fy2 = max(faces, key=lambda b: (b[2]-b[0])*(b[3]-b[1]))
            face_crop = img[fy1:fy2, fx1:fx2]
        else:
            face_crop = img
        return self._db.add_from_image(name, face_crop, self._embedder)

    def list_identities(self) -> List[str]:
        return self._db.list_identities()

    def remove_identity(self, name: str):
        self._db.remove_identity(name)

    @property
    def db(self) -> FaceDatabase:
        return self._db

    def toggle(self):
        self.enabled = not self.enabled
        print(f"[FaceRecogPipeline] {'ENABLED' if self.enabled else 'DISABLED'}")

    def stop(self):
        self._running = False


# ── Module-level helpers (no self — faster call) ──────────────────────────────

def _inject(track: Dict, identity: str, conf: float):
    """Inject identity fields into track dict. Called every frame on cache hit."""
    track['identity']   = identity
    track['face_conf']  = conf
    track['face_label'] = (f"Person ({identity}) - {int(conf)}%"
                           if identity != "Unknown"
                           else f"Person (Unknown) - {int(conf)}%")


def _prepare_crop(frame: np.ndarray, bbox: tuple) -> Optional[np.ndarray]:
    """
    Extract and prepare person crop for face detection.
    - Clips to frame bounds
    - Checks minimum size
    - Uses only top 60% (face region)
    - Downscales to MAX_CROP_DIM if too large
    """
    x1, y1, x2, y2 = int(bbox[0]), int(bbox[1]), int(bbox[2]), int(bbox[3])
    h, w = frame.shape[:2]
    x1, y1 = max(0, x1), max(0, y1)
    x2, y2 = min(w, x2), min(h, y2)

    cw, ch = x2 - x1, y2 - y1
    if cw < MIN_CROP_W or ch < MIN_CROP_H:
        return None

    # Use only top FACE_REGION_FRAC of the person (face is in upper body)
    face_y2 = y1 + int(ch * FACE_REGION_FRAC)
    crop = frame[y1:face_y2, x1:x2]

    # Downscale if too large — reduces face detector compute
    ch2, cw2 = crop.shape[:2]
    if max(cw2, ch2) > MAX_CROP_DIM:
        scale = MAX_CROP_DIM / max(cw2, ch2)
        crop = cv2.resize(crop,
                          (int(cw2 * scale), int(ch2 * scale)),
                          interpolation=cv2.INTER_LINEAR)
    return crop
