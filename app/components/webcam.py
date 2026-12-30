
import cv2
import queue
import threading

import av
import streamlit as st

from streamlit_webrtc import VideoProcessorBase, webrtc_streamer

from src.face_detector import FaceDetector
from src.predictor import MaskPredictor
from src.visualization import DetectionVisualizer
from src.compliance import ComplianceDetector


# ---------------------------------------------------------
# CONFIGURATION
# ---------------------------------------------------------

CLASSIFICATION_INTERVAL = 2
TRACK_IOU_THRESHOLD = 0.30


COMPLIANCE_COLORS = {
    "SAFE": (0, 200, 0),
    "VIOLATION": (0, 0, 255),
    "UNCERTAIN": (0, 200, 255),
}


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
        "compliance": {
            "status": "UNCERTAIN",
            "class_name": "uncertain",
            "confidence": 0.0,
            "message": "Waiting for classification.",
            "is_compliant": False,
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
        self.compliance_detector = ComplianceDetector()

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

            if frame is None:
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
    # CLASSIFICATION + COMPLIANCE WORKER
    # -----------------------------------------------------

    def _classification_worker(self):

        while not self.stop_event.is_set():

            try:

                frame, faces = (
                    self.classification_queue.get(timeout=0.1)
                )

            except queue.Empty:

                continue

            if frame is None:
                continue

            try:

                predictions = []

                for face in faces:

                    # Step 1: Mask classification.
                    result = self.predictor.predict_from_frame(
                        frame,
                        face,
                    )

                    # Step 2: Compliance evaluation.
                    compliance_result = (
                        self.compliance_detector.evaluate(result)
                    )

                    result["compliance"] = compliance_result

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
    # COMPLIANCE STATISTICS
    # -----------------------------------------------------

    @staticmethod
    def get_compliance_summary(detections):

        summary = {
            "SAFE": 0,
            "VIOLATION": 0,
            "UNCERTAIN": 0,
            "total_faces": len(detections),
        }

        for detection in detections:

            result = detection["result"]

            compliance = result.get(
                "compliance",
                uncertain_result()["compliance"],
            )

            status = compliance.get(
                "status",
                "UNCERTAIN",
            )

            if status in summary:
                summary[status] += 1

        total = summary["total_faces"]

        summary["compliance_rate"] = (
            summary["SAFE"] / total * 100
            if total > 0
            else 0.0
        )

        return summary

    # -----------------------------------------------------
    # DRAW COMPLIANCE LABEL
    # -----------------------------------------------------

    @staticmethod
    def draw_compliance_label(image, face, result):

        compliance = result.get(
            "compliance",
            uncertain_result()["compliance"],
        )

        status = compliance.get(
            "status",
            "UNCERTAIN",
        )

        color = COMPLIANCE_COLORS.get(
            status,
            COMPLIANCE_COLORS["UNCERTAIN"],
        )

        x = int(face["x"])
        y = int(face["y"])
        height = int(face["height"])

        label_y = min(
            image.shape[0] - 10,
            y + height + 22,
        )

        cv2.putText(
            image,
            f"COMPLIANCE: {status}",
            (x, label_y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            color,
            2,
            cv2.LINE_AA,
        )

    # -----------------------------------------------------
    # DRAW LIVE COMPLIANCE DASHBOARD
    # -----------------------------------------------------

    @staticmethod
    def draw_compliance_dashboard(image, summary):

        overlay = image.copy()

        cv2.rectangle(
            overlay,
            (10, 105),
            (330, 235),
            (15, 25, 45),
            -1,
        )

        cv2.addWeighted(
            overlay,
            0.75,
            image,
            0.25,
            0,
            image,
        )

        x = 22
        y = 132

        cv2.putText(
            image,
            "COMPLIANCE MONITOR",
            (x, y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )

        entries = [
            ("SAFE", summary["SAFE"]),
            ("VIOLATION", summary["VIOLATION"]),
            ("UNCERTAIN", summary["UNCERTAIN"]),
        ]

        y += 27

        for label, count in entries:

            color = COMPLIANCE_COLORS[label]

            cv2.putText(
                image,
                f"{label}: {count}",
                (x, y),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.48,
                color,
                2,
                cv2.LINE_AA,
            )

            y += 24

        cv2.putText(
            image,
            f"COMPLIANCE RATE: "
            f"{summary['compliance_rate']:.1f}%",
            (x, y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.48,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )

    # -----------------------------------------------------
    # WEBRTC FRAME PROCESSING
    # -----------------------------------------------------

    def recv(self, frame):

        image = frame.to_ndarray(format="bgr24")

        # Mirror the camera frame horizontally.
        # Detection and classification use this same mirrored frame,
        # keeping bounding boxes and predictions correctly aligned.
        image = cv2.flip(image, 1)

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

        # Draw original classification boxes.
        for detection in detections:

            self.visualizer.draw_face(
                image,
                detection["face"],
                detection["result"],
            )

            # Draw compliance status below each face.
            self.draw_compliance_label(
                image,
                detection["face"],
                detection["result"],
            )

        # Preserve existing dashboard.
        self.visualizer.draw_dashboard(
            image,
            detections,
        )

        # Draw compliance statistics.
        summary = self.get_compliance_summary(detections)

        # self.draw_compliance_dashboard(
        #     image,
        #     summary,
        # )

        return av.VideoFrame.from_ndarray(
            image,
            format="bgr24",
        )

    # -----------------------------------------------------
    # THREAD CLEANUP
    # -----------------------------------------------------

    def stop(self):

        self.stop_event.set()

        put_latest(self.frame_queue, None)
        put_latest(self.classification_queue, None)

    def __del__(self):

        self.stop()


# ---------------------------------------------------------
# STREAMLIT WEBCAM PAGE
# ---------------------------------------------------------

def show_webcam():

    st.markdown(
        "Monitor faces, mask classifications, and live "
        "compliance statuses directly through your device camera."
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
            "Compliance Monitoring",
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
        2. Click START to begin live detection.
        3. Use the Switch Camera button below the camera to change
           between front and rear camera modes.
        4. View the SAFE, VIOLATION, and UNCERTAIN labels on the feed.
        5. Click STOP when you finish monitoring.
        """
    )

    # -----------------------------------------------------
    # CAMERA STATE
    # -----------------------------------------------------

    if "camera_facing_mode" not in st.session_state:

        st.session_state.camera_facing_mode = "user"

    camera_facing_mode = st.session_state.camera_facing_mode

    # -----------------------------------------------------
    # WEBRTC STREAM
    # -----------------------------------------------------

    webrtc_streamer(
        key=f"optimized-mask-detection-{camera_facing_mode}",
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
                "facingMode": {
                    "ideal": camera_facing_mode
                },
            },
            "audio": False,
        },
        async_processing=True,
    )

    # -----------------------------------------------------
    # SWITCH CAMERA BUTTON
    # -----------------------------------------------------

    if camera_facing_mode == "user":

        button_label = "🔄 Switch to Rear Camera"
        current_camera = "Front Camera"

    else:

        button_label = "🔄 Switch to Front Camera"
        current_camera = "Rear Camera"

    st.caption(f"Current camera mode: {current_camera}")

    if st.button(
        button_label,
        key="switch_webcam_button",
        width="stretch",
        type="primary",
    ):

        if st.session_state.camera_facing_mode == "user":

            st.session_state.camera_facing_mode = "environment"

        else:

            st.session_state.camera_facing_mode = "user"

        st.rerun()

    st.divider()

    # -----------------------------------------------------
    # COMPLIANCE LEGEND
    # -----------------------------------------------------

    st.markdown("### Compliance Status Legend")

    col1, col2, col3 = st.columns(3)

    col1.success("SAFE")
    col2.error("VIOLATION")
    col3.warning("UNCERTAIN")

    st.caption(
        "Compliance rate = SAFE faces / Total detected faces. "
        "Uncertain predictions are not counted as compliant."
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
                    Classification and Compliance Worker
                </div>
                <div class="feature-description">
                    Classifies detected faces using MobileNetV2
                    and evaluates their compliance status.
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.caption(
        "The latest available frame and classification job are retained "
        "to reduce processing delays. Compliance results are reused "
        "between classification updates."
    )

    st.warning(
        "If the camera does not start, check browser camera permissions "
        "and close other applications currently using the camera."
    )
