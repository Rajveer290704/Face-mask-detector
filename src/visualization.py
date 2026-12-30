
import cv2
import time


class DetectionVisualizer:

    COLORS = {
        "with_mask": (0, 200, 0),
        "improper_mask": (0, 220, 255),
        "without_mask": (0, 0, 255),
        "uncertain": (180, 180, 180)
    }

    LABELS = {
        "with_mask": "WITH MASK",
        "improper_mask": "IMPROPER MASK",
        "without_mask": "WITHOUT MASK",
        "uncertain": "UNCERTAIN"
    }

    def __init__(self):

        self.previous_time = time.perf_counter()
        self.fps = 0.0

    def calculate_fps(self):
        """
        Calculate smoothed FPS.
        """

        current_time = time.perf_counter()

        elapsed = current_time - self.previous_time

        if elapsed > 0:

            current_fps = 1.0 / elapsed

            if self.fps == 0:
                self.fps = current_fps

            else:
                self.fps = (
                    0.8 * self.fps +
                    0.2 * current_fps
                )

        self.previous_time = current_time

        return self.fps

    def draw_face(self, frame, face, result):
        """
        Draw bounding box and prediction label.
        """

        if result is None:
            return frame

        x = face["x"]
        y = face["y"]
        w = face["width"]
        h = face["height"]

        class_name = result["class_name"]
        confidence = result["confidence"]

        color = self.COLORS.get(
            class_name,
            (255, 255, 255)
        )

        label = self.LABELS.get(
            class_name,
            class_name.upper()
        )

        label = f"{label}: {confidence:.1%}"

        font = cv2.FONT_HERSHEY_SIMPLEX
        font_scale = 0.55
        thickness = 2

        (text_width, text_height), baseline = cv2.getTextSize(
            label,
            font,
            font_scale,
            thickness
        )

        label_y = max(y - 10, text_height + 10)

        # Draw bounding box.
        cv2.rectangle(
            frame,
            (x, y),
            (x + w, y + h),
            color,
            2
        )

        # Draw label background.
        cv2.rectangle(
            frame,
            (x, label_y - text_height - 8),
            (x + text_width + 8, label_y + baseline),
            color,
            -1
        )

        # Draw label text.
        cv2.putText(
            frame,
            label,
            (x + 4, label_y - 3),
            font,
            font_scale,
            (255, 255, 255),
            thickness
        )

        return frame

    def draw_dashboard(self, frame, detections):
        """
        Draw category counts and FPS dashboard.
        """

        counts = {
            "with_mask": 0,
            "improper_mask": 0,
            "without_mask": 0,
            "uncertain": 0
        }

        for detection in detections:

            result = detection.get("result")

            if result is None:
                continue

            class_name = result["class_name"]

            if class_name in counts:
                counts[class_name] += 1

        total_faces = sum(counts.values())

        fps = self.calculate_fps()

        overlay_height = 180
        overlay_width = 340

        overlay = frame.copy()

        cv2.rectangle(
            overlay,
            (10, 10),
            (overlay_width, overlay_height),
            (25, 25, 25),
            -1
        )

        # Apply transparency.
        cv2.addWeighted(
            overlay,
            0.75,
            frame,
            0.25,
            0,
            frame
        )

        font = cv2.FONT_HERSHEY_SIMPLEX

        cv2.putText(
            frame,
            "MASK DETECTION SYSTEM",
            (22, 35),
            font,
            0.62,
            (255, 255, 255),
            2
        )

        cv2.putText(
            frame,
            f"Total Faces: {total_faces}",
            (22, 62),
            font,
            0.55,
            (255, 255, 255),
            1
        )

        cv2.putText(
            frame,
            f"With Mask: {counts['with_mask']}",
            (22, 88),
            font,
            0.52,
            self.COLORS["with_mask"],
            2
        )

        cv2.putText(
            frame,
            f"Improper Mask: {counts['improper_mask']}",
            (22, 112),
            font,
            0.52,
            self.COLORS["improper_mask"],
            2
        )

        cv2.putText(
            frame,
            f"Without Mask: {counts['without_mask']}",
            (22, 136),
            font,
            0.52,
            self.COLORS["without_mask"],
            2
        )

        cv2.putText(
            frame,
            f"Uncertain: {counts['uncertain']}",
            (22, 160),
            font,
            0.52,
            self.COLORS["uncertain"],
            2
        )

        # FPS indicator.
        cv2.putText(
            frame,
            f"FPS: {fps:.1f}",
            (frame.shape[1] - 130, 30),
            font,
            0.65,
            (255, 255, 255),
            2
        )

        return frame


if __name__ == "__main__":
    print("DetectionVisualizer module loaded successfully.")
