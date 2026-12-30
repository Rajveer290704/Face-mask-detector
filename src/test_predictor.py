
import cv2

from src.face_detector import FaceDetector
from src.predictor import MaskPredictor
from src.visualization import DetectionVisualizer
from src.prediction_smoother import PredictionSmoother


def open_camera():
    """
    Try multiple Windows camera backends and camera indexes.
    """

    camera_options = [
        (0, cv2.CAP_DSHOW),
        (0, cv2.CAP_MSMF),
        (0, cv2.CAP_ANY),
        (1, cv2.CAP_DSHOW),
        (1, cv2.CAP_MSMF)
    ]

    for camera_index, backend in camera_options:

        print(
            f"Trying camera index {camera_index}, "
            f"backend {backend}..."
        )

        camera = cv2.VideoCapture(camera_index, backend)

        if camera.isOpened():

            success, frame = camera.read()

            if success and frame is not None:
                print(
                    f"Webcam connected successfully "
                    f"using index {camera_index}."
                )
                return camera

        camera.release()

    raise RuntimeError(
        "Unable to access webcam. Check camera permissions "
        "and close other applications using the camera."
    )

def main():

    detector = FaceDetector()
    predictor = MaskPredictor()
    visualizer = DetectionVisualizer()
    smoother = PredictionSmoother(history_size=5)

    camera = open_camera()

    if not camera.isOpened():
        raise RuntimeError("Unable to access webcam.")

    camera.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

    print("Real-time Mask Detection Started")
    print("Press Q to exit.")

    try:

        while True:

            success, frame = camera.read()

            if not success:
                print("Unable to read webcam frame.")
                break

            # Detect faces.
            faces = detector.detect_faces(frame)

            detections = []

            for face in faces:

                # Crop, preprocess and predict.
                result = predictor.predict_from_frame(
                    frame,
                    face
                )

                if result is None:
                    continue

                detections.append({
                    "face": face,
                    "result": result
                })
                # Stabilize predictions
                detections = smoother.update(detections)

            # Draw bounding boxes.
            for detection in detections:

                visualizer.draw_face(
                    frame,
                    detection["face"],
                    detection["result"]
                )

            # Draw dashboard and FPS.
            frame = visualizer.draw_dashboard(
                frame,
                detections
            )

            cv2.imshow(
                "AI Face Mask Detection System",
                frame
            )

            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

    finally:

        camera.release()
        cv2.destroyAllWindows()

        print("Mask Detection Stopped.")


if __name__ == "__main__":
    main()
