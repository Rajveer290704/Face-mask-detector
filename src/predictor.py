
import cv2
import numpy as np
import tensorflow as tf

from pathlib import Path


CLASS_NAMES = [
    "with_mask",
    "improper_mask",
    "without_mask"
]


class MaskPredictor:

    def __init__(
        self,
        model_path="models/mask_classifier.keras",
        image_size=(224, 224),
        padding_ratio=0.10,
        confidence_threshold=0.60
    ):

        self.model_path = Path(model_path)
        self.image_size = image_size
        self.padding_ratio = padding_ratio
        self.confidence_threshold = confidence_threshold

        if not self.model_path.exists():
            raise FileNotFoundError(
                f"Mask classifier not found: {self.model_path}"
            )

        self.model = tf.keras.models.load_model(
            str(self.model_path)
        )

        print("Mask classification model loaded successfully.")

    def crop_face(self, frame, face):
        """
        Crop a detected face with padding.
        """

        image_height, image_width = frame.shape[:2]

        x = face["x"]
        y = face["y"]
        w = face["width"]
        h = face["height"]

        pad_x = int(w * self.padding_ratio)
        pad_y = int(h * self.padding_ratio)

        x1 = max(0, x - pad_x)
        y1 = max(0, y - pad_y)

        x2 = min(image_width, x + w + pad_x)
        y2 = min(image_height, y + h + pad_y)

        if x2 <= x1 or y2 <= y1:
            return None

        return frame[y1:y2, x1:x2]

    def preprocess_face(self, face_image):
        """
        Convert face image into MobileNetV2 input format.
        """

        if face_image is None or face_image.size == 0:
            return None

        # Convert BGR to RGB.
        face_rgb = cv2.cvtColor(
            face_image,
            cv2.COLOR_BGR2RGB
        )

        # Resize image.
        face_resized = cv2.resize(
            face_rgb,
            self.image_size
        )

        # Convert to float32.
        face_array = face_resized.astype(np.float32)

        # Add batch dimension.
        # Normalization is already included inside the model.
        return np.expand_dims(face_array, axis=0)

    def predict(self, face_image):
        """
        Predict mask category and confidence.
        """

        processed_face = self.preprocess_face(face_image)

        if processed_face is None:
            return None

        predictions = self.model.predict(
            processed_face,
            verbose=0
        )

        probabilities = predictions[0]

        predicted_index = int(np.argmax(probabilities))

        confidence = float(probabilities[predicted_index])

        class_name = CLASS_NAMES[predicted_index]

        # Apply confidence threshold.
        if confidence < self.confidence_threshold:
            class_name = "uncertain"

        return {
            "class_name": class_name,
            "confidence": confidence,
            "probabilities": {
                CLASS_NAMES[i]: float(probabilities[i])
                for i in range(len(CLASS_NAMES))
            }
        }

    def predict_from_frame(self, frame, face):
        """
        Crop, preprocess and classify a detected face.
        """

        face_crop = self.crop_face(frame, face)

        return self.predict(face_crop)


if __name__ == "__main__":
    print("MaskPredictor module loaded successfully.")
