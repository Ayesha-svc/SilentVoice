import cv2
import os

# Gesture names
gestures = ["thumbs_up", "peace", "open_palm"]

# Number of images for each gesture
images_per_gesture = 100

# Create folders if they don't exist
for gesture in gestures:
    folder = os.path.join("dataset", gesture)
    os.makedirs(folder, exist_ok=True)

    print(f"\nReady to capture: {gesture}")
    print("Press SPACE to capture an image")
    print("Press Q to stop")

    cap = cv2.VideoCapture(0)

    count = 0

    while count < images_per_gesture:
        success, frame = cap.read()

        if not success:
            print("Could not access camera")
            break

        # Display instructions
        cv2.putText(
            frame,
            f"Gesture: {gesture}",
            (20, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            (0, 255, 0),
            2
        )

        cv2.putText(
            frame,
            f"Images: {count}/{images_per_gesture}",
            (20, 80),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 255, 0),
            2
        )

        cv2.putText(
            frame,
            "Press SPACE to capture | Q to quit",
            (20, 120),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 255, 0),
            2
        )

        cv2.imshow("SilentVoice Dataset Capture", frame)

        key = cv2.waitKey(1)

        # SPACE key captures image
        if key == 32:
            filename = os.path.join(
                folder,
                f"{gesture}_{count}.jpg"
            )

            cv2.imwrite(filename, frame)

            print(f"Captured: {filename}")

            count += 1

        # Q key quits
        elif key == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()

print("\nDataset capture completed!")