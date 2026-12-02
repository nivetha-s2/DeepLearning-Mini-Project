import tensorflow as tf
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.metrics import (
    confusion_matrix,
    classification_report,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score
)

# -----------------------------
# Configuration
# -----------------------------

MODEL_PATH = "vehicle_classifier.keras"

DATASET_PATH = "dataset/Vehicles"

CLASS_NAMES = [
    "Auto Rickshaws",
    "Bikes",
    "Cars",
    "Motorcycles"
]

IMAGE_SIZE = (224, 224)
BATCH_SIZE = 32
SEED = 42


# -----------------------------
# Load Model
# -----------------------------

print("Loading model...")

model = tf.keras.models.load_model(MODEL_PATH)

print("Model loaded successfully.")


# -----------------------------
# Load Validation Dataset
# -----------------------------

validation_dataset = tf.keras.utils.image_dataset_from_directory(
    DATASET_PATH,
    labels="inferred",
    label_mode="int",
    class_names=CLASS_NAMES,
    image_size=IMAGE_SIZE,
    batch_size=BATCH_SIZE,
    validation_split=0.2,
    subset="validation",
    seed=SEED,
    shuffle=False
)


# -----------------------------
# Predictions
# -----------------------------

print("\nGenerating predictions...")

y_true = []
y_pred = []

for images, labels in validation_dataset:

    predictions = model.predict(images, verbose=0)

    predicted_classes = np.argmax(predictions, axis=1)

    y_true.extend(labels.numpy())
    y_pred.extend(predicted_classes)


y_true = np.array(y_true)
y_pred = np.array(y_pred)


# -----------------------------
# Accuracy
# -----------------------------

accuracy = accuracy_score(y_true, y_pred)

print("\n==============================")
print("MODEL EVALUATION")
print("==============================")

print(f"\nAccuracy: {accuracy:.4f}")


# -----------------------------
# Precision
# -----------------------------

precision = precision_score(
    y_true,
    y_pred,
    average="weighted",
    zero_division=0
)

print(f"Precision: {precision:.4f}")


# -----------------------------
# Recall
# -----------------------------

recall = recall_score(
    y_true,
    y_pred,
    average="weighted",
    zero_division=0
)

print(f"Recall: {recall:.4f}")


# -----------------------------
# F1 Score
# -----------------------------

f1 = f1_score(
    y_true,
    y_pred,
    average="weighted",
    zero_division=0
)

print(f"F1 Score: {f1:.4f}")


# -----------------------------
# Classification Report
# -----------------------------

print("\n==============================")
print("CLASSIFICATION REPORT")
print("==============================\n")

print(
    classification_report(
        y_true,
        y_pred,
        target_names=CLASS_NAMES,
        zero_division=0
    )
)


# -----------------------------
# Confusion Matrix
# -----------------------------

cm = confusion_matrix(y_true, y_pred)

print("\nConfusion Matrix:")
print(cm)


# -----------------------------
# Plot Confusion Matrix
# -----------------------------

plt.figure(figsize=(8, 6))

sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=CLASS_NAMES,
    yticklabels=CLASS_NAMES
)

plt.xlabel("Predicted Label")
plt.ylabel("True Label")
plt.title("Vehicle Type Classification - Confusion Matrix")

plt.tight_layout()

plt.savefig(
    "confusion_matrix.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()

print("\nConfusion matrix saved as confusion_matrix.png")