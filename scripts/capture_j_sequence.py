
import cv2
import mediapipe as mp
import numpy as np
import os

# Dataset settings
DATASET_PATH = "dataset/alphabet_sequences/J"
SEQUENCE_LENGTH = 30
TOTAL_SEQUENCES = 50

os.makedirs(DATASET_PATH, exist_ok=True)

# MediaPipe setup
mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils

hands = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=2,
    min_detection_confidence=0.6,
    min_tracking_confidence=0.6
)

camera = None

# Count previously saved sequences
sequence_count = len([
    f for f in os.listdir(DATASET_PATH)
    if f.lower().endswith(".npy")
])

def get_both_hand_landmarks(result):
    """Return 126 values: 63 for each hand."""

    if not result.multi_hand_landmarks:
        return None

    if len(result.multi_hand_landmarks) != 2:
        return None

    hand_data = {}

    for landmarks, handedness in zip(
        result.multi_hand_landmarks,
        result.multi_handedness
    ):
        label = handedness.classification[0].label

        values = []

        for point in landmarks.landmark:
            values.extend([point.x, point.y, point.z])

        hand_data[label] = values

    if "Left" not in hand_data or "Right" not in hand_data:
        return None

    # Keep the hand order consistent
    return hand_data["Left"] + hand_data["Right"]


try:
    camera = cv2.VideoCapture(0)

    if not camera.isOpened():
        raise RuntimeError("Could not open webcam.")

    print("\nSilentVoice - ISL Letter J Collection")
    print("SPACE = Record | Q = Quit")
    print("Both hands must be visible.")

    while sequence_count < TOTAL_SEQUENCES:

        success, frame = camera.read()

        if not success:
            print("Could not read webcam.")
            break

        display = cv2.flip(frame, 1)
        rgb = cv2.cvtColor(display, cv2.COLOR_BGR2RGB)
        result = hands.process(rgb)

        if result.multi_hand_landmarks:
            for hand_landmarks in result.multi_hand_landmarks:
                mp_drawing.draw_landmarks(
                    display,
                    hand_landmarks,
                    mp_hands.HAND_CONNECTIONS
                )

        both_hands = get_both_hand_landmarks(result)

        status = (
            "BOTH HANDS DETECTED"
            if both_hands is not None
            else "SHOW BOTH HANDS"
        )

        cv2.putText(
            display,
            f"LETTER J | {sequence_count}/{TOTAL_SEQUENCES}",
            (10, 35),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 255, 0),
            2
        )

        cv2.putText(
            display,
            status,
            (10, 70),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 255, 0) if both_hands else (0, 0, 255),
            2
        )

        cv2.putText(
            display,
            "SPACE: Record 30 frames | Q: Quit",
            (10, 105),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (255, 255, 255),
            2
        )

        cv2.imshow("SilentVoice - J Movement", display)

        key = cv2.waitKey(1) & 0xFF

        if key == ord("q"):
            print("Collection paused.")
            break

        if key == ord(" "):

            if both_hands is None:
                print("Both hands must be visible. Try again.")
                continue

            sequence = []
            recording = True

            print("Recording J movement. Perform the complete movement.")

            while len(sequence) < SEQUENCE_LENGTH:

                success, frame = camera.read()

                if not success:
                    print("Camera read failed.")
                    recording = False
                    break

                display = cv2.flip(frame, 1)
                rgb = cv2.cvtColor(display, cv2.COLOR_BGR2RGB)
                result = hands.process(rgb)

                current_landmarks = get_both_hand_landmarks(result)

                if result.multi_hand_landmarks:
                    for hand_landmarks in result.multi_hand_landmarks:
                        mp_drawing.draw_landmarks(
                            display,
                            hand_landmarks,
                            mp_hands.HAND_CONNECTIONS
                        )

                # Only accept frames containing both hands
                if current_landmarks is not None:
                    sequence.append(current_landmarks)

                cv2.putText(
                    display,
                    f"Recording: {len(sequence)}/{SEQUENCE_LENGTH}",
                    (10, 35),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.8,
                    (0, 0, 255),
                    2
                )

                cv2.imshow("SilentVoice - J Movement", display)

                recording_key = cv2.waitKey(1) & 0xFF

                if recording_key == ord("q"):
                    recording = False
                    break

            if recording and len(sequence) == SEQUENCE_LENGTH:

                sequence_count += 1

                filename = os.path.join(
                    DATASET_PATH,
                    f"J_{sequence_count}.npy"
                )

                np.save(filename, np.array(sequence, dtype=np.float32))

                print(
                    f"Saved J sequence: "
                    f"{sequence_count}/{TOTAL_SEQUENCES}"
                )

            elif not recording:
                print("Recording stopped. Sequence not saved.")

            else:
                print("Sequence incomplete. Try again.")

    print(f"\nJ collection progress: {sequence_count}/{TOTAL_SEQUENCES}")

finally:
    if camera is not None:
        camera.release()

    cv2.destroyAllWindows()
    hands.close()

print("Webcam closed.")
