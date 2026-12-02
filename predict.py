import tensorflow as tf
import numpy as np


# ==============================
# MODEL
# ==============================

MODEL_PATH = "vehicle_classifier.keras"

CLASS_NAMES = [
    "Auto Rickshaws",
    "Bikes",
    "Cars",
    "Motorcycles"
]

model = tf.keras.models.load_model(MODEL_PATH)


# ==============================
# PREDICTION FUNCTION
# ==============================

def predict_vehicle(image_path):

    image = tf.keras.utils.load_img(
        image_path,
        target_size=(224, 224)
    )

    image_array = tf.keras.utils.img_to_array(image)

    image_array = image_array / 255.0

    image_array = np.expand_dims(
        image_array,
        axis=0
    )

    predictions = model.predict(
        image_array,
        verbose=0
    )

    predicted_index = np.argmax(predictions[0])

    predicted_class = CLASS_NAMES[predicted_index]

    confidence = float(
        predictions[0][predicted_index]
    )

    return predicted_class, confidence


# ==============================
# TEST
# ==============================

if __name__ == "__main__":

    image_path = input(
        "Enter image path: "
    )

    vehicle, confidence = predict_vehicle(
        image_path
    )

    print("\nPrediction Result")
    print("-------------------------")
    print("Vehicle:", vehicle)
    print(
        f"Confidence: {confidence:.2%}"
    )