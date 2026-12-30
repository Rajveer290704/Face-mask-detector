
from collections import deque
import numpy as np


CLASS_NAMES = [
    "with_mask",
    "improper_mask",
    "without_mask"
]


class PredictionSmoother:

    def __init__(
        self,
        history_size=5,
        iou_threshold=0.3,
        max_missing_frames=10,
        confidence_threshold=0.60
    ):

        self.history_size = history_size
        self.iou_threshold = iou_threshold
        self.max_missing_frames = max_missing_frames
        self.confidence_threshold = confidence_threshold

        self.tracks = {}
        self.next_track_id = 0
        self.frame_count = 0

    @staticmethod
    def calculate_iou(box1, box2):
        """
        Calculate Intersection over Union between two boxes.
        """

        x1 = max(box1["x"], box2["x"])
        y1 = max(box1["y"], box2["y"])

        x2 = min(
            box1["x"] + box1["width"],
            box2["x"] + box2["width"]
        )

        y2 = min(
            box1["y"] + box1["height"],
            box2["y"] + box2["height"]
        )

        intersection = (
            max(0, x2 - x1) *
            max(0, y2 - y1)
        )

        area1 = box1["width"] * box1["height"]
        area2 = box2["width"] * box2["height"]

        union = area1 + area2 - intersection

        return intersection / union if union > 0 else 0

    def update(self, detections):
        """
        Match faces across frames and smooth predictions.
        """

        self.frame_count += 1

        candidates = []

        # Find possible matches between current faces and tracks.
        for detection_index, detection in enumerate(detections):

            for track_id, track in self.tracks.items():

                iou = self.calculate_iou(
                    detection["face"],
                    track["box"]
                )

                if iou >= self.iou_threshold:

                    candidates.append(
                        (iou, detection_index, track_id)
                    )

        # Highest IoU matches are processed first.
        candidates.sort(reverse=True)

        matched_detections = set()
        matched_tracks = set()

        assignments = {}

        for iou, detection_index, track_id in candidates:

            if detection_index in matched_detections:
                continue

            if track_id in matched_tracks:
                continue

            assignments[detection_index] = track_id

            matched_detections.add(detection_index)
            matched_tracks.add(track_id)

        # Update tracks with current detections.
        for detection_index, detection in enumerate(detections):

            result = detection["result"]

            probabilities = np.array(
                [
                    result["probabilities"]["with_mask"],
                    result["probabilities"]["improper_mask"],
                    result["probabilities"]["without_mask"]
                ],
                dtype=np.float32
            )

            if detection_index in assignments:

                track_id = assignments[detection_index]
                track = self.tracks[track_id]

            else:

                track_id = self.next_track_id
                self.next_track_id += 1

                track = {
                    "history": deque(
                        maxlen=self.history_size
                    )
                }

                self.tracks[track_id] = track

            track["history"].append(probabilities)

            track["box"] = detection["face"].copy()
            track["last_seen"] = self.frame_count

            # Calculate average probabilities.
            average_probabilities = np.mean(
                list(track["history"]),
                axis=0
            )

            predicted_index = int(
                np.argmax(average_probabilities)
            )

            confidence = float(
                average_probabilities[predicted_index]
            )

            class_name = CLASS_NAMES[predicted_index]

            # Apply threshold to smoothed predictions.
            if confidence < self.confidence_threshold:
                class_name = "uncertain"

            detection["result"] = {
                "class_name": class_name,
                "confidence": confidence,
                "probabilities": {
                    CLASS_NAMES[i]: float(
                        average_probabilities[i]
                    )
                    for i in range(len(CLASS_NAMES))
                }
            }

            detection["track_id"] = track_id

        # Remove tracks not detected for too many frames.
        expired_tracks = [
            track_id
            for track_id, track in self.tracks.items()
            if (
                self.frame_count - track["last_seen"]
                > self.max_missing_frames
            )
        ]

        for track_id in expired_tracks:
            del self.tracks[track_id]

        return detections


if __name__ == "__main__":
    print("PredictionSmoother module loaded successfully.")
