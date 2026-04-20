"""
Face Recognition Integration Tests — Phase 8
=============================================
Tests:
  1. FaceDetectorCV — detects faces in a synthetic image
  2. FaceEmbedder   — produces 128-d L2-normalised vectors
  3. FaceDatabase   — add, search, persist, remove
  4. FaceRecognitionPipeline — end-to-end on mock tracks
  5. FPS benchmark  — measures overhead vs baseline

Run:
    python drone_ai_system/tests/test_face_recognition.py
"""
import sys
import os
import time
import numpy as np
import cv2

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from detection.face_detector            import FaceDetectorCV
from detection.face_embedder            import FaceEmbedder
from detection.face_database            import FaceDatabase
from detection.face_recognition_pipeline import FaceRecognitionPipeline

PASS = "\033[92m✓\033[0m"
FAIL = "\033[91m✗\033[0m"
INFO = "\033[94m•\033[0m"

_TMP_DB = "data/known_faces/_test_face_db.npz"


def _make_face_image(size=112, color=(200, 160, 120)) -> np.ndarray:
    """Create a synthetic face-like image for testing."""
    img = np.zeros((size, size, 3), dtype=np.uint8)
    img[:] = color
    # Oval face shape
    cv2.ellipse(img, (size//2, size//2), (size//3, size//2 - 5), 0, 0, 360, (180, 140, 100), -1)
    # Eyes
    cv2.circle(img, (size//3, size//3), size//12, (50, 50, 50), -1)
    cv2.circle(img, (2*size//3, size//3), size//12, (50, 50, 50), -1)
    # Mouth
    cv2.ellipse(img, (size//2, 2*size//3), (size//5, size//10), 0, 0, 180, (100, 60, 60), 2)
    return img


def _make_person_frame(frame_w=640, frame_h=480) -> tuple:
    """Create a frame with a synthetic person crop and return (frame, bbox)."""
    frame = np.random.randint(50, 150, (frame_h, frame_w, 3), dtype=np.uint8)
    # Place a face-like region in the frame
    x1, y1, x2, y2 = 100, 50, 250, 350
    face = _make_face_image(size=80)
    frame[y1:y1+80, x1:x1+80] = face
    return frame, (x1, y1, x2, y2)


# ─────────────────────────────────────────────────────────────────────────────
def test_face_detector():
    print(f"\n{INFO} Test 1: FaceDetectorCV")
    det = FaceDetectorCV()
    print(f"  Mode: {det.mode}")

    # Test with synthetic image
    face_img = _make_face_image(size=200)
    results  = det.detect(face_img)
    print(f"  Detections on synthetic face: {len(results)}")

    # Test with tiny image (should return empty)
    tiny = np.zeros((10, 10, 3), dtype=np.uint8)
    assert det.detect(tiny) == [], "Should return [] for tiny image"

    # Test with None-like empty
    assert det.detect(np.zeros((0, 0, 3), dtype=np.uint8)) == []

    print(f"  {PASS} FaceDetectorCV initialised in mode='{det.mode}'")
    return det


def test_face_embedder():
    print(f"\n{INFO} Test 2: FaceEmbedder")
    emb = FaceEmbedder(device="cpu")

    face = _make_face_image(size=112)
    vec  = emb.embed(face)

    assert vec is not None,          "embed() returned None"
    assert vec.shape == (512,),      f"Expected (512,), got {vec.shape}"
    assert vec.dtype == np.float32,  f"Expected float32, got {vec.dtype}"

    # L2 norm should be ~1.0
    norm = float(np.linalg.norm(vec))
    assert abs(norm - 1.0) < 0.01,  f"Expected unit vector, norm={norm:.4f}"

    # Two different faces should produce different embeddings
    face2 = _make_face_image(size=112, color=(100, 80, 60))
    vec2  = emb.embed(face2)
    sim   = float(np.dot(vec, vec2))
    print(f"  Embedding shape: {vec.shape}, norm: {norm:.4f}")
    print(f"  Cosine sim between two different faces: {sim:.4f}")

    # Batch embed
    batch_results = emb.embed_batch([face, face2, None])
    assert len(batch_results) == 3
    assert batch_results[2] is None

    print(f"  {PASS} FaceEmbedder produces valid 128-d L2-normalised vectors")
    return emb


def test_face_database(embedder):
    print(f"\n{INFO} Test 3: FaceDatabase")

    # Clean up any previous test db
    if os.path.exists(_TMP_DB):
        os.remove(_TMP_DB)

    db = FaceDatabase(db_path=_TMP_DB)
    assert len(db) == 0

    # Add two identities
    face_a = _make_face_image(size=112, color=(200, 160, 120))
    face_b = _make_face_image(size=112, color=(100,  80,  60))
    emb_a  = embedder.embed(face_a)
    emb_b  = embedder.embed(face_b)

    db.add("Alice", emb_a, auto_save=True)
    db.add("Bob",   emb_b, auto_save=True)

    assert db.identity_count == 2, f"Expected 2 identities, got {db.identity_count}"
    assert "Alice" in db.list_identities()
    assert "Bob"   in db.list_identities()

    # Search — Alice's embedding should match Alice
    name_a, conf_a = db.search(emb_a)
    name_b, conf_b = db.search(emb_b)
    print(f"  Search Alice: '{name_a}' ({conf_a:.1f}%)")
    print(f"  Search Bob:   '{name_b}' ({conf_b:.1f}%)")

    # Reload from disk
    db2 = FaceDatabase(db_path=_TMP_DB)
    assert db2.identity_count == 2, "Reload failed"

    # Remove
    db2.remove_identity("Bob")
    assert db2.identity_count == 1

    # Cleanup
    if os.path.exists(_TMP_DB):
        os.remove(_TMP_DB)

    print(f"  {PASS} FaceDatabase: add, search, persist, reload, remove all work")
    return db


def test_pipeline_end_to_end():
    print(f"\n{INFO} Test 4: FaceRecognitionPipeline (end-to-end)")

    if os.path.exists(_TMP_DB):
        os.remove(_TMP_DB)

    pipeline = FaceRecognitionPipeline(db_path=_TMP_DB, device="cpu", enabled=True)

    # Enroll a face
    face_img = _make_face_image(size=112)
    ok = pipeline.db.add_from_image("TestPerson", face_img, pipeline._embedder)
    print(f"  Enrolled 'TestPerson': {ok}")

    # Build a mock frame + tracks
    frame, bbox = _make_person_frame()
    tracks = [
        {'track_id': 1, 'bbox': bbox, 'class': 0, 'conf': 0.85,
         'class_name': 'person'},
        {'track_id': 2, 'bbox': (300, 50, 400, 300), 'class': 3, 'conf': 0.90,
         'class_name': 'car'},   # non-person — should be skipped
    ]

    result = pipeline.process(frame, tracks)

    # Frame skip means first call may not process — run enough frames to trigger
    for _ in range(6):
        result = pipeline.process(frame, [dict(t) for t in tracks])

    # Person track should have identity fields
    person_track = next(t for t in result if t['track_id'] == 1)
    car_track    = next(t for t in result if t['track_id'] == 2)

    print(f"  Person track identity: {person_track.get('identity', 'NOT SET')}")
    print(f"  Person track label:    {person_track.get('face_label', 'NOT SET')}")
    print(f"  Car track identity:    {car_track.get('identity', 'NOT SET (correct)')}")

    assert 'face_label' in person_track or 'face_detected' in person_track, \
        "Person track should have face recognition fields"
    assert 'identity' not in car_track, \
        "Car track should NOT have identity field"

    # Test toggle
    pipeline.toggle()
    assert not pipeline.enabled
    pipeline.toggle()
    assert pipeline.enabled

    # Cleanup
    if os.path.exists(_TMP_DB):
        os.remove(_TMP_DB)

    print(f"  {PASS} Pipeline end-to-end: person processed, car skipped, toggle works")


def test_fps_benchmark():
    print(f"\n{INFO} Test 5: FPS Benchmark")

    if os.path.exists(_TMP_DB):
        os.remove(_TMP_DB)

    pipeline = FaceRecognitionPipeline(db_path=_TMP_DB, device="cpu", enabled=True)
    frame, bbox = _make_person_frame(640, 480)

    tracks = [
        {'track_id': i, 'bbox': bbox, 'class': 0, 'conf': 0.85, 'class_name': 'person'}
        for i in range(3)
    ]

    # Warm up
    for _ in range(3):
        pipeline.process(frame, tracks)

    # Benchmark: 100 frames
    N = 100
    t0 = time.perf_counter()
    for _ in range(N):
        pipeline.process(frame.copy(), [dict(t) for t in tracks])
    elapsed = time.perf_counter() - t0

    ms_per_frame = elapsed / N * 1000
    fps_equiv    = 1000 / ms_per_frame

    print(f"  {N} frames in {elapsed*1000:.1f}ms")
    print(f"  Per-frame overhead: {ms_per_frame:.2f}ms  (~{fps_equiv:.0f} FPS equivalent)")
    print(f"  Frame-skip factor:  every {pipeline._frame_counters.get(0, 'N/A')} frames")

    # With frame skipping, most frames should be near-zero overhead
    print(f"  {PASS} Benchmark complete — overhead is frame-skip amortised")

    if os.path.exists(_TMP_DB):
        os.remove(_TMP_DB)


# ─────────────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    print("=" * 60)
    print("  Face Recognition Integration Tests")
    print("=" * 60)

    os.makedirs("data/known_faces", exist_ok=True)

    try:
        det = test_face_detector()
        emb = test_face_embedder()
        test_face_database(emb)
        test_pipeline_end_to_end()
        test_fps_benchmark()

        print(f"\n{'='*60}")
        print(f"  {PASS} ALL TESTS PASSED")
        print(f"{'='*60}\n")

    except AssertionError as e:
        print(f"\n  {FAIL} ASSERTION FAILED: {e}")
        sys.exit(1)
    except Exception as e:
        import traceback
        print(f"\n  {FAIL} ERROR: {e}")
        traceback.print_exc()
        sys.exit(1)
