
import queue
import threading

import av
import streamlit as st

from streamlit_webrtc import VideoProcessorBase, webrtc_streamer

from src.face_detector import FaceDetector
from src.predictor import MaskPredictor
from src.visualization import DetectionVisualizer


# ---------------------------------------------------------
# CONFIGURATION
# ---------------------------------------------------------

CLASSIFICATION_INTERVAL = 2
TRACK_IOU_THRESHOLD = 0.30


# ---------------------------------------------------------
# HELPER FUNCTIONS
# ---------------------------------------------------------

def uncertain_result():

    return {
        "class_name": "uncertain",
        "confidence": 0.0,
        "probabilities": {
            "with_mask": 0.0,
            "improper_mask": 0.0,
            "without_mask": 0.0,
        },
    }


def put_latest(target_queue, item):

    try:
        target_queue.put_nowait(item)
        return

    except queue.Full:
        pass

    try:
        target_queue.get_nowait()
    except queue.Empty:
        pass

    try:
        target_queue.put_nowait(item)
    except queue.Full:
        pass


# ---------------------------------------------------------
# WEBCAM PROCESSOR
# ---------------------------------------------------------

class MaskDetectionProcessor(VideoProcessorBase):

    def __init__(self):

        self.detector = FaceDetector()
        self.predictor = MaskPredictor()
        self.visualizer = DetectionVisualizer()

        self.frame_queue = queue.Queue(maxsize=1)
        self.classification_queue = queue.Queue(maxsize=1)

        self.lock = threading.Lock()
        self.stop_event = threading.Event()

        self.latest_detections = []
        self.latest_results = {}

        self.previous_faces = []
        self.next_track_id = 1
        self.processed_frames = 0

        self.face_thread = threading.Thread(
            target=self._face_detection_worker,
            daemon=True,
            name="Face-Detection-Worker",
        )

        self.classification_thread = threading.Thread(
            target=self._classification_worker,
            daemon=True,
            name="Mask-Classification-Worker",
        )

        self.face_thread.start()
        self.classification_thread.start()

    # -----------------------------------------------------
    # IOU CALCULATION
    # -----------------------------------------------------

    @staticmethod
    def _iou(face_a, face_b):

        ax1 = face_a["x"]
        ay1 = face_a["y"]
        ax2 = ax1 + face_a["width"]
        ay2 = ay1 + face_a["height"]

        bx1 = face_b["x"]
        by1 = face_b["y"]
        bx2 = bx1 + face_b["width"]
        by2 = by1 + face_b["height"]

        x1 = max(ax1, bx1)
        y1 = max(ay1, by1)
        x2 = min(ax2, bx2)
        y2 = min(ay2, by2)

        intersection = max(0, x2 - x1) * max(0, y2 - y1)

        area_a = face_a["width"] * face_a["height"]
        area_b = face_b["width"] * face_b["height"]

        union = area_a + area_b - intersection

        if union <= 0:
            return 0.0

        return intersection / union

    # -----------------------------------------------------
    # TRACKING
    # -----------------------------------------------------

    def _assign_track_ids(self, faces):

        available_previous = set(
            range(len(self.previous_faces))
        )

        tracked_faces = []

        for face in faces:

            best_index = None
            best_iou = 0.0

            for index in available_previous:

                previous_face = self.previous_faces[index]

                overlap = self._iou(face, previous_face)

                if overlap > best_iou:
                    best_iou = overlap
                    best_index = index

            if (
                best_index is not None
                and best_iou >= TRACK_IOU_THRESHOLD
            ):

                track_id = self.previous_faces[
                    best_index
                ]["track_id"]

                available_previous.remove(best_index)

            else:

                track_id = self.next_track_id
                self.next_track_id += 1

            tracked_face = face.copy()
            tracked_face["track_id"] = track_id

            tracked_faces.append(tracked_face)

        self.previous_faces = [
            face.copy() for face in tracked_faces
        ]

        return tracked_faces

    # -----------------------------------------------------
    # FACE DETECTION WORKER
    # -----------------------------------------------------

    def _face_detection_worker(self):

        while not self.stop_event.is_set():

            try:

                frame = self.frame_queue.get(timeout=0.1)

            except queue.Empty:

                continue

            try:

                faces = self.detector.detect_faces(frame)

                faces = self._assign_track_ids(faces)

                with self.lock:

                    active_ids = {
                        face["track_id"] for face in faces
                    }

                    self.latest_results = {
                        track_id: result
                        for track_id, result
                        in self.latest_results.items()
                        if track_id in active_ids
                    }

                    self.latest_detections = [
                        {
                            "face": face.copy(),
                            "result": self.latest_results.get(
                                face["track_id"],
                                uncertain_result(),
                            ),
                        }
                        for face in faces
                    ]

                self.processed_frames += 1

                if (
                    self.processed_frames
                    % CLASSIFICATION_INTERVAL == 0
                    and faces
                ):

                    job = (
                        frame.copy(),
                        [face.copy() for face in faces],
                    )

                    put_latest(
                        self.classification_queue,
                        job,
                    )

            except Exception as error:

                print(
                    "Face detection worker error:",
                    error,
                )

    # -----------------------------------------------------
    # CLASSIFICATION WORKER
    # -----------------------------------------------------

    def _classification_worker(self):

        while not self.stop_event.is_set():

            try:

                frame, faces = (
                    self.classification_queue.get(timeout=0.1)
                )

            except queue.Empty:

                continue

            try:

                predictions = []

                for face in faces:

                    result = self.predictor.predict_from_frame(
                        frame,
                        face,
                    )

                    predictions.append(
                        (face["track_id"], result)
                    )

                with self.lock:

                    for track_id, result in predictions:

                        self.latest_results[track_id] = result

                    for detection in self.latest_detections:

                        track_id = detection["face"]["track_id"]

                        if track_id in self.latest_results:

                            detection["result"] = (
                                self.latest_results[track_id]
                            )

            except Exception as error:

                print(
                    "Classification worker error:",
                    error,
                )

    # -----------------------------------------------------
    # WEBRTC FRAME PROCESSING
    # -----------------------------------------------------

    def recv(self, frame):

        image = frame.to_ndarray(format="bgr24")

        put_latest(
            self.frame_queue,
            image.copy(),
        )

        with self.lock:

            detections = [
                {
                    "face": item["face"].copy(),
                    "result": item["result"].copy(),
                }
                for item in self.latest_detections
            ]

        for detection in detections:

            self.visualizer.draw_face(
                image,
                detection["face"],
                detection["result"],
            )

        self.visualizer.draw_dashboard(
            image,
            detections,
        )

        return av.VideoFrame.from_ndarray(
            image,
            format="bgr24",
        )

    # -----------------------------------------------------
    # THREAD CLEANUP
    # -----------------------------------------------------

    def stop(self):

        self.stop_event.set()

        # Wake workers waiting on empty queues.
        put_latest(self.frame_queue, None)
        put_latest(self.classification_queue, None)

    def __del__(self):

        self.stop()


# ---------------------------------------------------------
# STREAMLIT WEBCAM PAGE
# ---------------------------------------------------------

def show_webcam():

    st.markdown(
        "Monitor faces and mask classifications directly "
        "through your device camera."
    )

    st.divider()

    # -----------------------------------------------------
    # MONITORING INFORMATION
    # -----------------------------------------------------

    col1, col2, col3 = st.columns(3)

    with col1:

        st.metric(
            "Face Detection",
            "Real-time",
        )

    with col2:

        st.metric(
            "Classification",
            f"Every {CLASSIFICATION_INTERVAL} frames",
        )

    with col3:

        st.metric(
            "Tracking",
            "Enabled",
        )

    st.divider()

    # -----------------------------------------------------
    # CAMERA INSTRUCTIONS
    # -----------------------------------------------------

    st.markdown("### Camera Monitoring")

    st.info(
        """
        **Before starting:**

        1. Allow camera permission when your browser requests it.
        2. Select the correct camera if multiple cameras are available.
        3. Click START to begin live detection.
        4. Click STOP when you finish monitoring.
        """
    )

    # -----------------------------------------------------
    # WEBRTC STREAM
    # -----------------------------------------------------

    webrtc_streamer(
        key="optimized-mask-detection",
        video_processor_factory=MaskDetectionProcessor,
        rtc_configuration={
            "iceServers": [
                {
                    "urls": [
                        "stun:stun.l.google.com:19302"
                    ]
                }
            ]
        },
        media_stream_constraints={
            "video": {
                "width": {"ideal": 640},
                "height": {"ideal": 480},
                "frameRate": {
                    "ideal": 30,
                    "max": 30,
                },
            },
            "audio": False,
        },
        async_processing=True,
    )

    st.divider()

    # -----------------------------------------------------
    # PIPELINE INFORMATION
    # -----------------------------------------------------

    st.markdown("### Processing Architecture")

    col1, col2 = st.columns(2)

    with col1:

        st.markdown(
            """
            <div class="feature-card">
                <div class="feature-title">
                    Face Detection Worker
                </div>
                <div class="feature-description">
                    Receives the latest camera frame and detects
                    face bounding boxes using OpenCV YuNet.
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with col2:

        st.markdown(
            """
            <div class="feature-card">
                <div class="feature-title">
                    Mask Classification Worker
                </div>
                <div class="feature-description">
                    Independently classifies detected faces using
                    the trained MobileNetV2 model.
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.caption(
        "The latest available frame and classification job are retained "
        "to reduce processing delays. Classification results are reused "
        "between updates."
    )

    st.warning(
        "If the camera does not start, check browser camera permissions "
        "and close other applications currently using the camera."
    )
