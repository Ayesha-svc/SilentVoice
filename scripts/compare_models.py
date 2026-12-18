import cv2
import numpy as np
import tensorflow as tf
from pathlib import Path

image = cv2.imread("test_frame.jpg")

if image is None:
    raise SystemExit("ERROR: test_frame.jpg was not found.")

models = {
    "CNN V1": "models/alphabet_model.keras",
    "CNN V2": "models/alphabet_model_v2.keras"
}

classes = list("ABCDEFGHIJKLMNOPQRSTUVWXYZ")

for model_name, model_path in models.items():
    if not Path(model_path).exists():
        print(f"\n{model_name}: model file not found.")
        continue

    model = tf.keras.models.load_model(model_path)

    for orientation in ["Normal", "Flipped"]:
        frame = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        if orientation == "Flipped":
            frame = cv2.flip(frame, 1)

        frame = cv2.resize(frame, (128, 128))
        frame = np.expand_dims(frame.astype("float32"), axis=0)

        predictions = model(frame, training=False).numpy()[0]
        top_indices = np.argsort(predictions)[-3:][::-1]

        print(f"\n{model_name} - {orientation}:")
        for index in top_indices:
            print(f"  {classes[index]}: {predictions[index] * 100:.2f}%")
