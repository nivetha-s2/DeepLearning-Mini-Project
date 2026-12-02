
import tensorflow as tf
import numpy as np
import matplotlib.pyplot as plt


# ============================================================
# 1. DATASET
# ============================================================

DATASET_PATH = "dataset/Vehicles"

CLASS_NAMES = [
    "Auto Rickshaws",
    "Bikes",
    "Cars",
    "Motorcycles"
]

train_dataset = tf.keras.utils.image_dataset_from_directory(
    DATASET_PATH,
    validation_split=0.2,
    subset="training",
    seed=42,
    image_size=(224, 224),
    batch_size=32,
    class_names=CLASS_NAMES
)

validation_dataset = tf.keras.utils.image_dataset_from_directory(
    DATASET_PATH,
    validation_split=0.2,
    subset="validation",
    seed=42,
    image_size=(224, 224),
    batch_size=32,
    class_names=CLASS_NAMES
)

print("Classes:", CLASS_NAMES)
print("Training batches:", len(train_dataset))
print("Validation batches:", len(validation_dataset))


# ============================================================
# 2. NORMALIZATION
# ============================================================

normalization_layer = tf.keras.layers.Rescaling(1.0 / 255)

train_dataset = train_dataset.map(
    lambda x, y: (normalization_layer(x), y)
)

validation_dataset = validation_dataset.map(
    lambda x, y: (normalization_layer(x), y)
)

print("Normalization completed!")


# ============================================================
# 3. CNN MODEL
# ============================================================

model = tf.keras.Sequential([

    tf.keras.layers.Input(shape=(224, 224, 3)),

    tf.keras.layers.Conv2D(
        32, (3, 3), activation="relu"
    ),
    tf.keras.layers.MaxPooling2D(),

    tf.keras.layers.Conv2D(
        64, (3, 3), activation="relu"
    ),
    tf.keras.layers.MaxPooling2D(),

    tf.keras.layers.Conv2D(
        128, (3, 3), activation="relu"
    ),
    tf.keras.layers.MaxPooling2D(),

    tf.keras.layers.Flatten(),

    tf.keras.layers.Dense(
        128, activation="relu"
    ),

    tf.keras.layers.Dropout(0.5),

    tf.keras.layers.Dense(
        4, activation="softmax"
    )
])

model.summary()


# ============================================================
# 4. COMPILE
# ============================================================

model.compile(
    optimizer="adam",
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)


# ============================================================
# 5. TRAIN
# ============================================================

history = model.fit(
    train_dataset,
    validation_data=validation_dataset,
    epochs=10
)


# ============================================================
# 6. EVALUATION
# ============================================================

loss, accuracy = model.evaluate(validation_dataset)

print("\nValidation Loss:", loss)
print("Validation Accuracy:", accuracy)


# ============================================================
# 7. PREDICTIONS
# ============================================================

y_true = []
y_pred = []

for images, labels in validation_dataset:

    predictions = model.predict(
        images,
        verbose=0
    )

    y_true.extend(labels.numpy())

    y_pred.extend(
        np.argmax(predictions, axis=1)
    )


y_true = np.array(y_true)
y_pred = np.array(y_pred)


# ============================================================
# 8. CONFUSION MATRIX
# ============================================================

num_classes = len(CLASS_NAMES)

cm = np.zeros(
    (num_classes, num_classes),
    dtype=int
)

for actual, predicted in zip(y_true, y_pred):

    cm[actual, predicted] += 1


print("\nConfusion Matrix:")
print(cm)


# ============================================================
# 9. CLASS-WISE ACCURACY
# ============================================================

print("\nClass-wise Accuracy:")

for i, class_name in enumerate(CLASS_NAMES):

    class_total = cm[i].sum()

    class_correct = cm[i, i]

    class_accuracy = (
        class_correct / class_total
    )

    print(
        f"{class_name}: "
        f"{class_accuracy:.2%}"
    )


# ============================================================
# 10. DISPLAY CONFUSION MATRIX
# ============================================================

plt.figure(figsize=(8, 6))

plt.imshow(cm)

plt.xticks(
    range(num_classes),
    CLASS_NAMES,
    rotation=45
)

plt.yticks(
    range(num_classes),
    CLASS_NAMES
)

plt.xlabel("Predicted")
plt.ylabel("Actual")

plt.title(
    "Vehicle Classification Confusion Matrix"
)

plt.colorbar()


for i in range(num_classes):

    for j in range(num_classes):

        plt.text(
            j,
            i,
            cm[i, j],
            ha="center",
            va="center"
        )


plt.tight_layout()

plt.show()

# ============================================================
# 11. SAVE MODEL
# ============================================================

model.save("vehicle_classifier.keras")

print("\nModel saved successfully!")