"""
TEST ONLY - Camera fallback test
Tests drone camera (ID 0) → laptop camera (ID 1) fallback logic
"""
import cv2
import sys
import os

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from camera.camera_selector import select_camera, probe_camera


def run_camera_test():
    print("=" * 45)
    print("  CAMERA FALLBACK TEST (Test Mode Only)")
    print("=" * 45)

    # Probe results
    drone_ok = probe_camera(0)
    laptop_ok = probe_camera(1)

    print(f"\n  Drone  camera (ID 0) : {'FOUND' if drone_ok else 'NOT FOUND'}")
    print(f"  Laptop camera (ID 1) : {'FOUND' if laptop_ok else 'NOT FOUND'}")

    # Auto select
    selected = select_camera(drone_source=0, fallback_source=1, verbose=True)
    print(f"\n  Selected source: {selected}")

    # Open selected camera and show live feed
    cap = cv2.VideoCapture(selected)
    if not cap.isOpened():
        print("\n  [ERROR] Could not open selected camera.")
        return

    print("\n  Showing live feed... Press Q to quit.\n")

    while True:
        ret, frame = cap.read()
        if not ret:
            print("  [ERROR] Failed to read frame.")
            break

        # Overlay source label
        label = f"Source: {'Drone Cam (ID 0)' if selected == 0 else 'Laptop Cam (ID 1)'}"
        cv2.putText(frame, label, (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
        cv2.putText(frame, "TEST MODE", (10, 65),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)

        cv2.imshow("Camera Fallback Test", frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()
    print("  Test complete.")


if __name__ == "__main__":
    run_camera_test()
