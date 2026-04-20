"""
Face Enrollment Utility
========================
Add known faces to the face database before running the drone system.

Usage:
    # Enroll from image file:
    python drone_ai_system/utils/enroll_face.py --name "Atharva" --image path/to/photo.jpg

    # Enroll from webcam (press SPACE to capture, Q to quit):
    python drone_ai_system/utils/enroll_face.py --name "Atharva" --webcam

    # List enrolled identities:
    python drone_ai_system/utils/enroll_face.py --list

    # Remove an identity:
    python drone_ai_system/utils/enroll_face.py --remove "Atharva"

    # Enroll multiple images for better accuracy:
    python drone_ai_system/utils/enroll_face.py --name "Atharva" --image img1.jpg
    python drone_ai_system/utils/enroll_face.py --name "Atharva" --image img2.jpg
    python drone_ai_system/utils/enroll_face.py --name "Atharva" --image img3.jpg
"""
import sys
import os
import argparse
import cv2

# Allow running from project root or from drone_ai_system/
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from detection.face_recognition_pipeline import FaceRecognitionPipeline
from config.settings import FACE_ENCODINGS_PATH, DEVICE


def build_pipeline() -> FaceRecognitionPipeline:
    db_path = FACE_ENCODINGS_PATH.rstrip("/\\") + "/face_db.npz"
    return FaceRecognitionPipeline(db_path=db_path, device=DEVICE, enabled=True)


def enroll_from_file(pipeline: FaceRecognitionPipeline, name: str, image_path: str):
    print(f"\nEnrolling '{name}' from: {image_path}")
    ok = pipeline.add_face_from_file(name, image_path)
    if ok:
        print(f"✓ Successfully enrolled '{name}'")
        print(f"  Database now has: {pipeline.list_identities()}")
    else:
        print(f"✗ Failed to enroll '{name}' — no face detected in image")
        print("  Tips: use a clear frontal face photo, good lighting, face fills ~30% of frame")


def enroll_from_webcam(pipeline: FaceRecognitionPipeline, name: str, source: int = 0):
    print(f"\nWebcam enrollment for '{name}'")
    print("  SPACE = capture face  |  Q = quit  |  Capture 3-5 photos for best accuracy\n")

    cap = cv2.VideoCapture(source, cv2.CAP_DSHOW)
    if not cap.isOpened():
        cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        print(f"Cannot open camera {source}")
        return

    count = 0
    while True:
        ret, frame = cap.read()
        if not ret:
            break

        display = frame.copy()
        cv2.putText(display, f"Enrolling: {name}  |  Captured: {count}",
                    (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        cv2.putText(display, "SPACE=capture  Q=quit",
                    (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 215, 255), 1)

        # Draw face detection preview
        faces = pipeline._face_det.detect(frame)
        for (fx1, fy1, fx2, fy2) in faces:
            cv2.rectangle(display, (fx1, fy1), (fx2, fy2), (0, 255, 0), 2)
            cv2.putText(display, "Face detected", (fx1, fy1 - 8),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)

        cv2.imshow("Face Enrollment", display)
        key = cv2.waitKey(1) & 0xFF

        if key == ord('q'):
            break
        elif key == ord(' '):
            if not faces:
                print("  No face detected — move closer or improve lighting")
                continue
            # Use largest face
            fx1, fy1, fx2, fy2 = max(faces, key=lambda b: (b[2]-b[0])*(b[3]-b[1]))
            face_crop = frame[fy1:fy2, fx1:fx2]
            ok = pipeline.add_face_from_file.__func__ if False else None
            ok = pipeline.db.add_from_image(name, face_crop, pipeline._embedder)
            if ok:
                count += 1
                print(f"  ✓ Captured {count} — keep going for better accuracy!")
            else:
                print("  ✗ Embedding failed — try again")

    cap.release()
    cv2.destroyAllWindows()
    print(f"\nEnrollment complete: {count} captures for '{name}'")
    print(f"Database identities: {pipeline.list_identities()}")


def main():
    parser = argparse.ArgumentParser(description="Face Enrollment Utility")
    parser.add_argument("--name",   type=str, help="Identity name to enroll")
    parser.add_argument("--image",  type=str, help="Path to face image file")
    parser.add_argument("--webcam", action="store_true", help="Enroll from webcam")
    parser.add_argument("--cam",    type=int, default=0, help="Webcam device index")
    parser.add_argument("--list",   action="store_true", help="List enrolled identities")
    parser.add_argument("--remove", type=str, help="Remove an identity from database")
    args = parser.parse_args()

    pipeline = build_pipeline()

    if args.list:
        ids = pipeline.list_identities()
        if ids:
            print(f"\nEnrolled identities ({len(ids)}):")
            for name in ids:
                count = sum(1 for n in pipeline.db._names if n == name)
                print(f"  • {name}  ({count} embeddings)")
        else:
            print("\nNo identities enrolled yet.")
        return

    if args.remove:
        pipeline.remove_identity(args.remove)
        return

    if not args.name:
        parser.print_help()
        print("\nError: --name is required for enrollment")
        return

    if args.image:
        enroll_from_file(pipeline, args.name, args.image)
    elif args.webcam:
        enroll_from_webcam(pipeline, args.name, args.cam)
    else:
        parser.print_help()
        print("\nError: specify --image or --webcam")


if __name__ == "__main__":
    main()
