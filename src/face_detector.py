
import cv2
from pathlib import Path


class FaceDetector:
    def __init__(
        self,
        model_path="models/face_detector/face_detection_yunet_2023mar.onnx",
        confidence_threshold=0.7,
        nms_threshold=0.3,
        top_k=5000
    ):
        self.model_path = Path(model_path)

        if not self.model_path.exists():
            raise FileNotFoundError(
                f"YuNet model not found: {self.model_path}\n"
                "Download the ONNX model and place it in models/face_detector/."
            )

        if not hasattr(cv2, "FaceDetectorYN"):
            raise RuntimeError(
                "Your OpenCV installation does not support FaceDetectorYN. "
                "Try upgrading opencv-python."
            )

        self.detector = cv2.FaceDetectorYN.create(
            str(self.model_path),
            "",
            (320, 320),
            confidence_threshold,
            nms_threshold,
            top_k
        )

    def detect_faces(self, frame):
        """
        Detect faces in a BGR image.

        Returns:
            List of dictionaries containing x, y, width, height,
            and detection confidence.
        """
        if frame is None or frame.size == 0:
            return []

        height, width = frame.shape[:2]

        self.detector.setInputSize((width, height))

        _, faces = self.detector.detect(frame)

        results = []

        if faces is None:
            return results

        for face in faces:
            x, y, w, h = face[:4].astype(int)

            # Keep bounding boxes inside the frame.
            x = max(0, x)
            y = max(0, y)
            w = min(w, width - x)
            h = min(h, height - y)

            if w <= 0 or h <= 0:
                continue

            results.append({
                "x": x,
                "y": y,
                "width": w,
                "height": h,
                "confidence": float(face[14])
            })

        return results


def run_webcam():
    detector = FaceDetector()

    camera = None

    backends = [
        ("Media Foundation", cv2.CAP_MSMF),
        ("DirectShow", cv2.CAP_DSHOW),
        ("Default", cv2.CAP_ANY)
    ]

    for name, backend in backends:
        print(f"Trying camera 0 using {name}...")

        cap = cv2.VideoCapture(0, backend)

        if cap.isOpened():
            success, frame = cap.read()

            if success and frame is not None:
                camera = cap
                print(f"Webcam connected successfully using {name}.")
                break

        cap.release()

    if camera is None:
        raise RuntimeError(
            "Unable to access webcam using available OpenCV backends. "
            "Check camera permissions and close other applications using it."
        )

    if not camera.isOpened():
        raise RuntimeError(
            "Could not access webcam. Check camera permissions "
            "or try another camera index."
        )

    camera.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

    print("Webcam started. Press Q to exit.")

    try:
        while True:
            success, frame = camera.read()

            if not success:
                print("Could not read webcam frame.")
                break

            faces = detector.detect_faces(frame)

            for face in faces:
                x = face["x"]
                y = face["y"]
                w = face["width"]
                h = face["height"]
                confidence = face["confidence"]

                cv2.rectangle(
                    frame,
                    (x, y),
                    (x + w, y + h),
                    (0, 255, 0),
                    2
                )

                label = f"Face: {confidence:.2f}"

                cv2.putText(
                    frame,
                    label,
                    (x, max(y - 10, 20)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (0, 255, 0),
                    2
                )

            cv2.putText(
                frame,
                f"Faces detected: {len(faces)}",
                (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (255, 255, 255),
                2
            )

            cv2.imshow("Face Detection - YuNet", frame)

            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

    finally:
        camera.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    run_webcam()
