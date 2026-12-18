
from pathlib import Path
import numpy as np
import tensorflow as tf

# -----------------------------
# PATHS AND SETTINGS
# -----------------------------

DATASET_PATH = Path(
    r"C:\Users\Ayesha Saha\OneDrive\Desktop"
    r"\RealSign-Indian-Sign-Language-Dataset-main"
    r"\RealSign-Indian-Sign-Language-Dataset-main\Dataset"
)

TEST_PATH = DATASET_PATH / "testing"
MODEL_PATH = Path("models/alphabet_model_v2.keras")

IMG_SIZE = (128, 128)
BATCH_SIZE = 32

# -----------------------------
# LOAD TEST DATA
# -----------------------------

test_data = tf.keras.utils.image_dataset_from_directory(
    TEST_PATH,
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    label_mode="int",
    shuffle=False
)

class_names = test_data.class_names
num_classes = len(class_names)

print("\nAlphabet classes:", class_names)

# -----------------------------
# LOAD EXISTING MODEL
# -----------------------------

model = tf.keras.models.load_model(MODEL_PATH)

# -----------------------------
# EVALUATE MODEL
# -----------------------------

loss, accuracy = model.evaluate(test_data, verbose=1)

print("\n========== V2 TEST RESULTS ==========")
print(f"Test Loss: {loss:.4f}")
print(f"Test Accuracy: {accuracy * 100:.2f}%")

# -----------------------------
# GET ACTUAL AND PREDICTED LABELS
# -----------------------------

actual_labels = []
predicted_labels = []

for images, labels in test_data:
    predictions = model.predict(images, verbose=0)

    actual_labels.extend(labels.numpy())
    predicted_labels.extend(np.argmax(predictions, axis=1))

actual_labels = np.array(actual_labels)
predicted_labels = np.array(predicted_labels)

# -----------------------------
# GENERATE CONFUSION MATRIX
# -----------------------------

cm = np.zeros((num_classes, num_classes), dtype=int)

np.add.at(cm, (actual_labels, predicted_labels), 1)

print("\n========== CONFUSION MATRIX ==========")
print("Rows = Actual letters")
print("Columns = Predicted letters\n")

header = "Actual/Pred " + " ".join(
    f"{letter:>5}" for letter in class_names
)
print(header)

for i, letter in enumerate(class_names):
    row = " ".join(f"{value:5d}" for value in cm[i])
    print(f"{letter:>11} {row}")

# -----------------------------
# PER-LETTER ACCURACY
# -----------------------------

print("\n========== PER-LETTER ACCURACY ==========")

for i, letter in enumerate(class_names):
    total = int(np.sum(cm[i]))
    correct = int(cm[i, i])

    percentage = (correct / total * 100) if total else 0

    print(
        f"{letter}: {correct}/{total} "
        f"correct ({percentage:.2f}%)"
    )

# -----------------------------
# MOST COMMON MISCLASSIFICATIONS
# -----------------------------

print("\n========== COMMON MISCLASSIFICATIONS ==========")

for i, letter in enumerate(class_names):
    mistakes = cm[i].copy()
    mistakes[i] = 0

    if np.sum(mistakes) == 0:
        continue

    print(f"\nActual {letter} was predicted as:")

    wrong_indices = np.argsort(mistakes)[::-1]

    shown = 0
    for j in wrong_indices:
        if mistakes[j] == 0:
            break

        print(f"  {class_names[j]}: {mistakes[j]} images")
        shown += 1

        if shown == 3:
            break

print("\n========== EVALUATION COMPLETED ==========")

