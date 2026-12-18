
from pathlib import Path
import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt

# Dataset and model paths
DATASET_DIR = Path(
    r"C:\Users\Ayesha Saha\OneDrive\Desktop\RealSign-Indian-Sign-Language-Dataset-main\RealSign-Indian-Sign-Language-Dataset-main\Dataset"
)

TEST_DIR = DATASET_DIR / "testing"
MODEL_PATH = Path("models/alphabet_model.keras")

IMG_SIZE = (128, 128)
BATCH_SIZE = 32
CLASSES = list("ABCDEFGHIJKLMNOPQRSTUVWXYZ")

# Check that the saved model exists
if not MODEL_PATH.exists():
    raise FileNotFoundError(f"Model not found: {MODEL_PATH}")

# Load the existing trained model
print("Loading saved alphabet model...")
model = tf.keras.models.load_model(MODEL_PATH)

# Load testing images
print("Loading testing dataset...")

test_data = tf.keras.utils.image_dataset_from_directory(
    TEST_DIR,
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    label_mode="int",
    shuffle=False
)

assert test_data.class_names == CLASSES

# Get actual labels
print("Collecting actual labels...")

actual_labels = np.concatenate([
    labels.numpy() for images, labels in test_data
])

# Predict letters
print("Predicting test images...")

predictions = model.predict(test_data)
predicted_labels = np.argmax(predictions, axis=1)

# Calculate confusion matrix
matrix = tf.math.confusion_matrix(
    actual_labels,
    predicted_labels,
    num_classes=26
).numpy()

# Overall accuracy
accuracy = np.mean(actual_labels == predicted_labels)

print("\nTest Accuracy: {:.2f}%".format(accuracy * 100))

# Per-letter accuracy
print("\nPER-LETTER ACCURACY")
print("-------------------")

for i, letter in enumerate(CLASSES):
    total = np.sum(matrix[i])
    correct = matrix[i][i]

    letter_accuracy = (correct / total) * 100 if total else 0

    print(
        f"{letter}: {correct}/{total} correct "
        f"({letter_accuracy:.2f}%)"
    )

# Display confusion matrix
print("\nConfusion Matrix:")
print(matrix)

# Create and save confusion matrix image
plt.figure(figsize=(15, 13))

plt.imshow(matrix, interpolation="nearest", cmap="Blues")
plt.title("SilentVoice - ISL Alphabet Confusion Matrix")
plt.colorbar()

plt.xticks(range(26), CLASSES)
plt.yticks(range(26), CLASSES)

plt.xlabel("Predicted Letter")
plt.ylabel("Actual Letter")

plt.tight_layout()

OUTPUT_PATH = Path("models/alphabet_confusion_matrix.png")
plt.savefig(OUTPUT_PATH, dpi=300, bbox_inches="tight")

plt.show()

print("\nEvaluation completed!")
print("Confusion matrix saved to:", OUTPUT_PATH)
