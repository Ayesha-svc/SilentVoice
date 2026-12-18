
from pathlib import Path

import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt

# ==========================================
# 1. PROJECT AND DATASET SETTINGS
# ==========================================

PROJECT_DIR = Path(__file__).resolve().parent.parent

DATASET_DIR = PROJECT_DIR / "Dataset"

TRAIN_DIR = DATASET_DIR / "Training"
VALIDATION_DIR = DATASET_DIR / "Validation"
TEST_DIR = DATASET_DIR / "Testing"

IMG_SIZE = (128, 128)
BATCH_SIZE = 32
EPOCHS = 25

CLASSES = list("ABCDEFGHIJKLMNOPQRSTUVWXYZ")

MODEL_DIR = PROJECT_DIR / "models"
MODEL_DIR.mkdir(exist_ok=True)

MODEL_PATH = MODEL_DIR / "alphabet_model_v2.keras"

# ==========================================
# 2. VERIFY DATASET FOLDERS
# ==========================================

print("\n========== DATASET VERIFICATION ==========")

for folder in [TRAIN_DIR, VALIDATION_DIR, TEST_DIR]:

    if not folder.exists():
        raise FileNotFoundError(
            f"Dataset folder not found: {folder}"
        )

    print(f"Found: {folder}")

# ==========================================
# 3. LOAD DATASETS
# ==========================================

print("\nLoading training dataset...")

train_data = tf.keras.utils.image_dataset_from_directory(
    TRAIN_DIR,
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    label_mode="int",
    shuffle=True,
    seed=42
)

print("\nLoading validation dataset...")

validation_data = tf.keras.utils.image_dataset_from_directory(
    VALIDATION_DIR,
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    label_mode="int",
    shuffle=False
)

print("\nLoading testing dataset...")

test_data = tf.keras.utils.image_dataset_from_directory(
    TEST_DIR,
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    label_mode="int",
    shuffle=False
)

# ==========================================
# 4. VERIFY ALPHABET CLASS ORDER
# ==========================================

print("\nChecking alphabet classes...")

assert train_data.class_names == CLASSES, (
    f"Training classes incorrect: {train_data.class_names}"
)

assert validation_data.class_names == CLASSES, (
    f"Validation classes incorrect: {validation_data.class_names}"
)

assert test_data.class_names == CLASSES, (
    f"Testing classes incorrect: {test_data.class_names}"
)

print("All 26 alphabet classes verified.")
print("Class order:", train_data.class_names)

# ==========================================
# 5. IMPROVE DATA LOADING PERFORMANCE
# ==========================================

AUTOTUNE = tf.data.AUTOTUNE

train_data = train_data.prefetch(
    buffer_size=AUTOTUNE
)

validation_data = validation_data.prefetch(
    buffer_size=AUTOTUNE
)

test_data = test_data.prefetch(
    buffer_size=AUTOTUNE
)

# ==========================================
# 6. DATA AUGMENTATION
# ==========================================

data_augmentation = tf.keras.Sequential([

    tf.keras.layers.RandomRotation(0.03),

    tf.keras.layers.RandomTranslation(
        height_factor=0.08,
        width_factor=0.08
    ),

    tf.keras.layers.RandomZoom(0.10),

    tf.keras.layers.RandomContrast(0.10)

], name="data_augmentation")

# ==========================================
# 7. BUILD IMPROVED CNN MODEL
# ==========================================

model = tf.keras.Sequential([

    tf.keras.layers.Input(
        shape=(128, 128, 3)
    ),

    tf.keras.layers.Rescaling(1.0 / 255),

    data_augmentation,

    # First convolution block
    tf.keras.layers.Conv2D(
        32,
        (3, 3),
        padding="same",
        activation="relu"
    ),

    tf.keras.layers.BatchNormalization(),

    tf.keras.layers.MaxPooling2D(),

    # Second convolution block
    tf.keras.layers.Conv2D(
        64,
        (3, 3),
        padding="same",
        activation="relu"
    ),

    tf.keras.layers.BatchNormalization(),

    tf.keras.layers.MaxPooling2D(),

    # Third convolution block
    tf.keras.layers.Conv2D(
        128,
        (3, 3),
        padding="same",
        activation="relu"
    ),

    tf.keras.layers.BatchNormalization(),

    tf.keras.layers.MaxPooling2D(),

    # Feature reduction
    tf.keras.layers.GlobalAveragePooling2D(),

    tf.keras.layers.Dense(
        128,
        activation="relu"
    ),

    tf.keras.layers.Dropout(0.5),

    # 26 alphabet classes
    tf.keras.layers.Dense(
        26,
        activation="softmax"
    )

])

# ==========================================
# 8. COMPILE MODEL
# ==========================================

model.compile(

    optimizer=tf.keras.optimizers.Adam(
        learning_rate=0.0005
    ),

    loss="sparse_categorical_crossentropy",

    metrics=["accuracy"]

)

print("\n========== MODEL ARCHITECTURE ==========")

model.summary()

# ==========================================
# 9. TRAINING CALLBACKS
# ==========================================

checkpoint = tf.keras.callbacks.ModelCheckpoint(

    filepath=str(MODEL_PATH),

    monitor="val_accuracy",

    save_best_only=True,

    mode="max",

    verbose=1

)

early_stopping = tf.keras.callbacks.EarlyStopping(

    monitor="val_loss",

    patience=5,

    restore_best_weights=True,

    verbose=1

)

reduce_lr = tf.keras.callbacks.ReduceLROnPlateau(

    monitor="val_loss",

    factor=0.5,

    patience=2,

    min_lr=0.00001,

    verbose=1

)

# ==========================================
# 10. TRAIN MODEL
# ==========================================

print("\n========================================")
print("STARTING SILENTVOICE CNN MODEL V2")
print("========================================\n")

history = model.fit(

    train_data,

    validation_data=validation_data,

    epochs=EPOCHS,

    callbacks=[
        checkpoint,
        early_stopping,
        reduce_lr
    ]

)

# ==========================================
# 11. LOAD BEST SAVED MODEL
# ==========================================

print("\nLoading best saved V2 model...")

if not MODEL_PATH.exists():
    raise FileNotFoundError(
        "Training completed without saving a model."
    )

best_model = tf.keras.models.load_model(
    MODEL_PATH
)

# ==========================================
# 12. EVALUATE MODEL
# ==========================================

print("\nEvaluating V2 model on test dataset...")

test_loss, test_accuracy = best_model.evaluate(
    test_data
)

print("\n========== V2 TEST RESULTS ==========")

print(f"Test Loss: {test_loss:.4f}")

print(f"Test Accuracy: {test_accuracy * 100:.2f}%")

# ==========================================
# 13. GENERATE CONFUSION MATRIX
# ==========================================

print("\nGenerating confusion matrix...")

actual_labels = np.concatenate([

    labels.numpy()

    for images, labels in test_data

])

predictions = best_model.predict(test_data)

predicted_labels = np.argmax(
    predictions,
    axis=1
)

matrix = tf.math.confusion_matrix(

    actual_labels,

    predicted_labels,

    num_classes=26

).numpy()

print("\n========== PER-LETTER ACCURACY ==========")

for i, letter in enumerate(CLASSES):

    total = np.sum(matrix[i])

    correct = matrix[i][i]

    accuracy = (
        correct / total * 100
        if total > 0 else 0
    )

    print(
        f"{letter}: {correct}/{total} "
        f"correct ({accuracy:.2f}%)"
    )

# ==========================================
# 14. SAVE CONFUSION MATRIX
# ==========================================

plt.figure(figsize=(15, 13))

plt.imshow(
    matrix,
    interpolation="nearest",
    cmap="Blues"
)

plt.title(
    "SilentVoice Alphabet Model V2 - Confusion Matrix"
)

plt.colorbar()

plt.xticks(
    range(26),
    CLASSES
)

plt.yticks(
    range(26),
    CLASSES
)

plt.xlabel("Predicted Letter")

plt.ylabel("Actual Letter")

plt.tight_layout()

CONFUSION_PATH = (
    MODEL_DIR / "alphabet_confusion_matrix_v2.png"
)

plt.savefig(
    CONFUSION_PATH,
    dpi=300,
    bbox_inches="tight"
)

plt.close()

# ==========================================
# 15. SAVE TRAINING ACCURACY GRAPH
# ==========================================

plt.figure(figsize=(10, 5))

plt.plot(
    history.history["accuracy"],
    label="Training Accuracy"
)

plt.plot(
    history.history["val_accuracy"],
    label="Validation Accuracy"
)

plt.title(
    "SilentVoice V2 - Training Accuracy"
)

plt.xlabel("Epoch")

plt.ylabel("Accuracy")

plt.legend()

plt.grid(True)

ACCURACY_PATH = (
    MODEL_DIR / "v2_training_accuracy.png"
)

plt.savefig(
    ACCURACY_PATH,
    dpi=300,
    bbox_inches="tight"
)

plt.close()

# ==========================================
# 16. TRAINING COMPLETION
# ==========================================

print("\n========================================")
print("SILENTVOICE MODEL V2 COMPLETED")
print("========================================")

print(f"Test Accuracy: {test_accuracy * 100:.2f}%")

print("Saved model:", MODEL_PATH)

print("Confusion matrix:", CONFUSION_PATH)

print("Training graph:", ACCURACY_PATH)

print("\nTraining process finished successfully!")
