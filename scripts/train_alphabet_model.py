
from pathlib import Path
import tensorflow as tf

# Dataset location
DATASET_DIR = Path(
    r"C:\Users\Ayesha Saha\OneDrive\Desktop\RealSign-Indian-Sign-Language-Dataset-main\RealSign-Indian-Sign-Language-Dataset-main\Dataset"
)

# Model settings
IMG_SIZE = (128, 128)
BATCH_SIZE = 32
EPOCHS = 20
CLASSES = list("ABCDEFGHIJKLMNOPQRSTUVWXYZ")

# Dataset folders
TRAIN_DIR = DATASET_DIR / "training"
VALIDATION_DIR = DATASET_DIR / "validation"
TEST_DIR = DATASET_DIR / "testing"

# Load datasets
print("Loading training dataset...")

train_data = tf.keras.utils.image_dataset_from_directory(
    TRAIN_DIR,
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    label_mode="int",
    shuffle=True,
    seed=42
)

print("Loading validation dataset...")

validation_data = tf.keras.utils.image_dataset_from_directory(
    VALIDATION_DIR,
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    label_mode="int",
    shuffle=False
)

print("Loading testing dataset...")

test_data = tf.keras.utils.image_dataset_from_directory(
    TEST_DIR,
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    label_mode="int",
    shuffle=False
)

# Confirm class order
assert train_data.class_names == CLASSES
assert validation_data.class_names == CLASSES
assert test_data.class_names == CLASSES

# Improve data-loading performance
AUTOTUNE = tf.data.AUTOTUNE

train_data = train_data.prefetch(buffer_size=AUTOTUNE)
validation_data = validation_data.prefetch(buffer_size=AUTOTUNE)
test_data = test_data.prefetch(buffer_size=AUTOTUNE)

# Build CNN model
model = tf.keras.Sequential([
    tf.keras.layers.Input(shape=(128, 128, 3)),

    tf.keras.layers.Rescaling(1.0 / 255),

    tf.keras.layers.Conv2D(32, (3, 3), activation="relu"),
    tf.keras.layers.MaxPooling2D(),

    tf.keras.layers.Conv2D(64, (3, 3), activation="relu"),
    tf.keras.layers.MaxPooling2D(),

    tf.keras.layers.Conv2D(128, (3, 3), activation="relu"),
    tf.keras.layers.MaxPooling2D(),

    tf.keras.layers.Flatten(),

    tf.keras.layers.Dense(128, activation="relu"),
    tf.keras.layers.Dropout(0.4),

    tf.keras.layers.Dense(26, activation="softmax")
])

# Compile model
model.compile(
    optimizer="adam",
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)

model.summary()

# Save the best model
MODEL_DIR = Path("models")
MODEL_DIR.mkdir(exist_ok=True)

MODEL_PATH = MODEL_DIR / "alphabet_model.keras"

checkpoint = tf.keras.callbacks.ModelCheckpoint(
    filepath=str(MODEL_PATH),
    monitor="val_accuracy",
    save_best_only=True,
    mode="max",
    verbose=1
)

early_stopping = tf.keras.callbacks.EarlyStopping(
    monitor="val_loss",
    patience=4,
    restore_best_weights=True,
    verbose=1
)

# Train model
print("\nStarting alphabet model training...\n")

history = model.fit(
    train_data,
    validation_data=validation_data,
    epochs=EPOCHS,
    callbacks=[checkpoint, early_stopping]
)

# Load best saved model
best_model = tf.keras.models.load_model(MODEL_PATH)

# Evaluate on test dataset
print("\nEvaluating on testing dataset...")

test_loss, test_accuracy = best_model.evaluate(test_data)

print(f"\nTest Loss: {test_loss:.4f}")
print(f"Test Accuracy: {test_accuracy * 100:.2f}%")

print("\nAlphabet model training completed!")
print("Saved model:", MODEL_PATH)
