"""
Batch Face Enrollment from Image Folders
=========================================
Put images of each person in their own subfolder under data/known_faces/
then run this script once. The system will remember them forever.

Folder structure:
    data/known_faces/
        Atharva/
            photo1.jpg
            photo2.jpg
            photo3.jpg
        John/
            john1.jpg
            john2.jpg

Run:
    python drone_ai_system/utils/enroll_faces_from_folder.py

    # Or from inside drone_ai_system/:
    python utils/enroll_faces_from_folder.py

    # Rebuild from scratch (clears existing database first):
    python utils/enroll_faces_from_folder.py --rebuild

    # Preview detected faces without saving:
    python utils/enroll_faces_from_folder.py --preview
"""
import sys
import os
import argparse
import cv2
import numpy as np

# Path setup — works from project root or drone_ai_system/
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from detection.face_detector  import FaceDetectorCV
from detection.face_embedder  import FaceEmbedder
from detection.face_database  import FaceDatabase
from config.settings import FACE_ENCODINGS_PATH, DEVICE

SUPPORTED_EXTS = {'.jpg', '.jpeg', '.png', '.bmp', '.webp'}


def find_image_folders(base_dir: str) -> dict:
    """
    Scan base_dir for subfolders. Each subfolder name = person identity.
    Returns {name: [image_path, ...]}
    """
    people = {}
    if not os.path.exists(base_dir):
        print(f"[Enroll] Directory not found: {base_dir}")
        return people

    for entry in sorted(os.listdir(base_dir)):
        full = os.path.join(base_dir, entry)
        if not os.path.isdir(full):
            continue
        images = [
            os.path.join(full, f)
            for f in sorted(os.listdir(full))
            if os.path.splitext(f)[1].lower() in SUPPORTED_EXTS
        ]
        if images:
            people[entry] = images
    return people


def enroll_person(name: str, image_paths: list,
                  detector: FaceDetectorCV,
                  embedder: FaceEmbedder,
                  db: FaceDatabase,
                  preview: bool = False) -> tuple:
    """
    Enroll all images for one person.
    Returns (enrolled_count, skipped_count)
    """
    enrolled = 0
    skipped  = 0

    print(f"\n  [{name}] Processing {len(image_paths)} image(s)...")

    for img_path in image_paths:
        img = cv2.imread(img_path)
        if img is None:
            print(f"    ✗ Cannot read: {os.path.basename(img_path)}")
            skipped += 1
            continue

        # Detect face in image — ALWAYS embed the face crop, not the whole image
        faces = detector.detect(img)

        if not faces:
            # No face detected by DNN — try resizing image first (handles very large photos)
            h, w = img.shape[:2]
            if max(h, w) > 1200:
                scale = 1200 / max(h, w)
                img_small = cv2.resize(img, (int(w*scale), int(h*scale)))
                faces = detector.detect(img_small)
                if faces:
                    # Scale face coords back to original
                    faces = [(int(x1/scale), int(y1/scale),
                              int(x2/scale), int(y2/scale))
                             for x1,y1,x2,y2 in faces]

        if not faces:
            print(f"    ⚠ No face detected in {os.path.basename(img_path)} "
                  f"— skipping (use a clear frontal face photo)")
            skipped += 1
            continue

        # Use the largest detected face crop
        fx1, fy1, fx2, fy2 = max(faces, key=lambda b: (b[2]-b[0]) * (b[3]-b[1]))
        # Add 10% padding around face for better ArcFace accuracy
        h, w = img.shape[:2]
        pad_x = int((fx2 - fx1) * 0.10)
        pad_y = int((fy2 - fy1) * 0.10)
        fx1 = max(0, fx1 - pad_x)
        fy1 = max(0, fy1 - pad_y)
        fx2 = min(w, fx2 + pad_x)
        fy2 = min(h, fy2 + pad_y)
        face_crop = img[fy1:fy2, fx1:fx2]

        if preview:
            _show_preview(img, faces, name, img_path)

        # Embed
        emb = embedder.embed(face_crop)
        if emb is None:
            print(f"    ✗ Embedding failed: {os.path.basename(img_path)}")
            skipped += 1
            continue

        # Store (don't auto-save each time — batch save at end)
        db.add(name, emb, auto_save=False)
        print(f"    ✓ {os.path.basename(img_path)}")
        enrolled += 1

    return enrolled, skipped


def _show_preview(img: np.ndarray, faces: list, name: str, path: str):
    """Show detected face boxes for preview mode."""
    display = img.copy()
    for (fx1, fy1, fx2, fy2) in faces:
        cv2.rectangle(display, (fx1, fy1), (fx2, fy2), (0, 255, 0), 2)
    cv2.putText(display, name, (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 0), 2)
    # Resize for display if too large
    h, w = display.shape[:2]
    if w > 800:
        scale = 800 / w
        display = cv2.resize(display, (800, int(h * scale)))
    cv2.imshow(f"Preview: {name} — {os.path.basename(path)}", display)
    cv2.waitKey(800)
    cv2.destroyAllWindows()


def main():
    parser = argparse.ArgumentParser(
        description="Batch enroll faces from image folders")
    parser.add_argument("--folder",  type=str, default=None,
                        help="Base folder (default: data/known_faces/)")
    parser.add_argument("--rebuild", action="store_true",
                        help="Clear existing database before enrolling")
    parser.add_argument("--preview", action="store_true",
                        help="Show detected faces during enrollment")
    args = parser.parse_args()

    # Resolve paths — handle running from project root OR drone_ai_system/
    script_dir   = os.path.dirname(os.path.abspath(__file__))
    # utils/ is inside drone_ai_system/, so parent = drone_ai_system/
    drone_dir    = os.path.normpath(os.path.join(script_dir, '..'))

    if args.folder:
        base_dir = args.folder
    else:
        # Try drone_ai_system/data/known_faces first, then project root
        candidate = os.path.join(drone_dir, FACE_ENCODINGS_PATH)
        if os.path.exists(candidate):
            base_dir = candidate
        else:
            base_dir = os.path.join(drone_dir, '..', FACE_ENCODINGS_PATH)
    base_dir = os.path.normpath(base_dir)

    db_path = os.path.join(base_dir, "face_db.npz")

    print("=" * 55)
    print("  Batch Face Enrollment")
    print("=" * 55)
    print(f"  Folder : {base_dir}")
    print(f"  DB     : {db_path}")
    print(f"  Device : {DEVICE}")
    print()

    # Scan for person folders
    people = find_image_folders(base_dir)
    if not people:
        print(f"No person subfolders found in: {base_dir}")
        print()
        print("Create folders like this:")
        print(f"  {base_dir}/")
        print(f"      Atharva/")
        print(f"          photo1.jpg")
        print(f"          photo2.jpg")
        print(f"      John/")
        print(f"          john.jpg")
        return

    print(f"Found {len(people)} person(s):")
    for name, imgs in people.items():
        print(f"  • {name:20s} — {len(imgs)} image(s)")
    print()

    # Init models
    print("Loading models...")
    detector = FaceDetectorCV(confidence_threshold=0.4)
    embedder = FaceEmbedder(device=DEVICE)
    db       = FaceDatabase(db_path=db_path)

    # Optionally clear existing database
    if args.rebuild:
        print("\n[Rebuild] Clearing existing database...")
        db._embeddings = np.empty((0, 512), dtype=np.float32)
        db._names      = []

    # Enroll each person
    print("\nEnrolling...")
    total_enrolled = 0
    total_skipped  = 0

    for name, image_paths in people.items():
        # Skip if already enrolled and not rebuilding
        if not args.rebuild and name in db.list_identities():
            existing = sum(1 for n in db._names if n == name)
            print(f"\n  [{name}] Already enrolled ({existing} embeddings) — skipping")
            print(f"    Use --rebuild to re-enroll from scratch")
            continue

        enrolled, skipped = enroll_person(
            name, image_paths, detector, embedder, db,
            preview=args.preview
        )
        total_enrolled += enrolled
        total_skipped  += skipped

    # Save once at the end (efficient)
    if total_enrolled > 0:
        db.save()

    # Summary
    print()
    print("=" * 55)
    print("  Enrollment Complete")
    print("=" * 55)
    print(f"  Enrolled : {total_enrolled} embeddings")
    print(f"  Skipped  : {total_skipped} images")
    print(f"  Database : {db.identity_count} identities, "
          f"{db.embedding_count} total embeddings")
    print()
    print("  Registered identities:")
    for identity in db.list_identities():
        count = sum(1 for n in db._names if n == identity)
        print(f"    • {identity:20s} ({count} embeddings)")
    print()
    print("  Run the drone system — enrolled people will be recognised automatically.")
    print("  Press I in the drone window to toggle face recognition on/off.")
    print("=" * 55)


if __name__ == "__main__":
    main()
