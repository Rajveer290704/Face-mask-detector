
import tempfile
import subprocess
from pathlib import Path

import cv2
import streamlit as st
import imageio_ffmpeg

from src.face_detector import FaceDetector
from src.predictor import MaskPredictor
from src.prediction_smoother import PredictionSmoother
from src.visualization import DetectionVisualizer


# ---------------------------------------------------------
# MODEL LOADING
# ---------------------------------------------------------

@st.cache_resource
def load_video_models():
    return FaceDetector(), MaskPredictor()


# ---------------------------------------------------------
# HELPER FUNCTIONS
# ---------------------------------------------------------

def calculate_iou(box_a, box_b):

    ax1, ay1 = box_a["x"], box_a["y"]
    ax2 = ax1 + box_a["width"]
    ay2 = ay1 + box_a["height"]

    bx1, by1 = box_b["x"], box_b["y"]
    bx2 = bx1 + box_b["width"]
    by2 = by1 + box_b["height"]

    ix1 = max(ax1, bx1)
    iy1 = max(ay1, by1)
    ix2 = min(ax2, bx2)
    iy2 = min(ay2, by2)

    intersection = max(0, ix2 - ix1) * max(0, iy2 - iy1)

    area_a = max(0, ax2 - ax1) * max(0, ay2 - ay1)
    area_b = max(0, bx2 - bx1) * max(0, by2 - by1)

    union = area_a + area_b - intersection

    return intersection / union if union > 0 else 0.0


def match_predictions(current_faces, previous_results):

    matched = []
    used_results = set()

    for current_face in current_faces:

        best_index = None
        best_iou = 0.15

        for index, previous in enumerate(previous_results):

            if index in used_results:
                continue

            score = calculate_iou(
                current_face,
                previous["face"],
            )

            if score > best_iou:
                best_iou = score
                best_index = index

        if best_index is not None:

            used_results.add(best_index)
            result = previous_results[best_index]["result"]

        else:

            result = {
                "class_name": "uncertain",
                "confidence": 0.0,
                "probabilities": {
                    "with_mask": 0.0,
                    "improper_mask": 0.0,
                    "without_mask": 0.0,
                },
            }

        matched.append({
            "face": current_face,
            "result": result,
        })

    return matched


# ---------------------------------------------------------
# VIDEO PROCESSING
# ---------------------------------------------------------

def process_video(uploaded_file, target_inference_fps=5):

    detector, predictor = load_video_models()

    smoother = PredictionSmoother()
    visualizer = DetectionVisualizer()

    statistics = {
        "with_mask": 0,
        "improper_mask": 0,
        "without_mask": 0,
        "uncertain": 0,
    }

    with tempfile.TemporaryDirectory() as temp_dir:

        safe_filename = Path(uploaded_file.name).name

        input_path = Path(temp_dir) / safe_filename
        intermediate_path = Path(temp_dir) / "processed_intermediate.mp4"
        output_path = Path(temp_dir) / "processed_video.mp4"

        input_path.write_bytes(uploaded_file.getvalue())

        capture = cv2.VideoCapture(str(input_path))

        if not capture.isOpened():
            raise RuntimeError("Unable to open uploaded video.")

        fps = capture.get(cv2.CAP_PROP_FPS)
        width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
        total_frames = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))

        if width <= 0 or height <= 0:
            capture.release()
            raise RuntimeError("Invalid video dimensions.")

        if fps <= 0:
            fps = 25.0

        inference_interval = max(
            1,
            round(fps / target_inference_fps),
        )

        fourcc = cv2.VideoWriter_fourcc(*"mp4v")

        writer = cv2.VideoWriter(
            str(intermediate_path),
            fourcc,
            fps,
            (width, height),
        )

        if not writer.isOpened():
            capture.release()
            raise RuntimeError("Unable to initialize video writer.")

        progress = st.progress(0)
        status = st.empty()

        frame_count = 0
        previous_results = []

        try:

            while True:

                success, frame = capture.read()

                if not success:
                    break

                faces = detector.detect_faces(frame)

                if frame_count % inference_interval == 0:

                    detections = []

                    for face in faces:

                        result = predictor.predict_from_frame(
                            frame,
                            face,
                        )

                        detections.append({
                            "face": face,
                            "result": result,
                        })

                    previous_results = smoother.update(detections)

                smoothed_detections = match_predictions(
                    faces,
                    previous_results,
                )

                for detection in smoothed_detections:

                    visualizer.draw_face(
                        frame,
                        detection["face"],
                        detection["result"],
                    )

                    class_name = detection["result"]["class_name"]

                    if class_name in statistics:
                        statistics[class_name] += 1

                visualizer.draw_dashboard(
                    frame,
                    smoothed_detections,
                )

                writer.write(frame)

                frame_count += 1

                if frame_count % 15 == 0:

                    if total_frames > 0:

                        progress.progress(
                            min(frame_count / total_frames, 1.0)
                        )

                    status.write(
                        f"Processing frames: {frame_count} / {total_frames}"
                    )

        finally:

            capture.release()
            writer.release()

        if frame_count == 0 or not intermediate_path.exists():
            raise RuntimeError("No video frames were processed.")

        # H.264 conversion for browser playback.
        ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()

        ffmpeg_command = [
            ffmpeg_exe,
            "-y",
            "-i", str(intermediate_path),
            "-i", str(input_path),

            "-map", "0:v:0",
            "-map", "1:a?",

            "-c:v", "libx264",
            "-preset", "ultrafast",
            "-crf", "23",
            "-pix_fmt", "yuv420p",

            "-c:a", "aac",
            "-b:a", "128k",

            "-movflags", "+faststart",
            "-shortest",

            str(output_path),
        ]

        status.write(
            "Converting processed video to browser-compatible format..."
        )

        conversion = subprocess.run(
            ffmpeg_command,
            capture_output=True,
            text=True,
        )

        if conversion.returncode != 0:

            raise RuntimeError(
                "H.264 conversion failed:\n"
                + conversion.stderr[-3000:]
            )

        if not output_path.exists() or output_path.stat().st_size == 0:
            raise RuntimeError("Converted video file is empty.")

        output_bytes = output_path.read_bytes()

        progress.progress(1.0)
        status.success("Video processing completed!")

    return output_bytes, statistics, frame_count


# ---------------------------------------------------------
# VIDEO DETECTION PAGE
# ---------------------------------------------------------

def show_video_detection():

    st.markdown(
        "Upload a recorded video to detect faces and classify "
        "their mask usage."
    )

    st.divider()

    # -----------------------------------------------------
    # VIDEO UPLOAD
    # -----------------------------------------------------

    st.markdown("### Upload Video")

    uploaded_file = st.file_uploader(
        "Choose a video file",
        type=["mp4", "avi", "mov", "mkv"],
        key="video_uploader",
    )

    if uploaded_file is None:

        st.info(
            "Upload an MP4, AVI, MOV, or MKV video to begin."
        )

        st.markdown(
            """
            <div class="feature-card">
                <div class="feature-icon">🎬</div>
                <div class="feature-title">Video Analysis</div>
                <div class="feature-description">
                    Upload a video containing one or more people.
                    The application will detect faces, classify
                    mask usage, and generate an annotated video.
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        return

    source_key = (
        uploaded_file.name,
        uploaded_file.size,
    )

    if st.session_state.get("video_source_key") != source_key:

        st.session_state["video_source_key"] = source_key

        st.session_state.pop("video_output", None)
        st.session_state.pop("video_statistics", None)
        st.session_state.pop("video_frame_count", None)

    # -----------------------------------------------------
    # VIDEO INFORMATION
    # -----------------------------------------------------

    file_size_mb = uploaded_file.size / (1024 * 1024)

    col1, col2 = st.columns(2)

    with col1:
        st.metric("Uploaded File", uploaded_file.name)

    with col2:
        st.metric("File Size", f"{file_size_mb:.2f} MB")

    st.divider()

    # -----------------------------------------------------
    # PROCESSING SETTINGS
    # -----------------------------------------------------

    st.markdown("### Detection Settings")

    target_inference_fps = st.slider(
        "AI Classification Frequency",
        min_value=1,
        max_value=15,
        value=5,
        step=1,
        help=(
            "Controls how many frames per second are sent "
            "to the mask classification model. Face detection "
            "still runs on every decoded frame."
        ),
    )

    st.caption(
        f"The model will perform approximately "
        f"{target_inference_fps} classification updates per second "
        "of source video, depending on the source frame rate."
    )

    st.divider()

    # -----------------------------------------------------
    # VIDEO PREVIEW
    # -----------------------------------------------------

    if "video_output" in st.session_state:

        st.markdown("### Processed Video")

        st.success(
            "Your video has been processed successfully."
        )

        st.video(
            st.session_state["video_output"],
            format="video/mp4",
        )

        st.download_button(
            label="⬇️ Download Processed Video",
            data=st.session_state["video_output"],
            file_name="mask_detection_output.mp4",
            mime="video/mp4",
            use_container_width=True,
        )

    else:

        st.markdown("### Original Video Preview")

        st.video(
            uploaded_file.getvalue(),
        )

    st.divider()

    # -----------------------------------------------------
    # PROCESSING BUTTON
    # -----------------------------------------------------

    if st.button(
        "🚀 Start Video Detection",
        type="primary",
        use_container_width=True,
    ):

        try:

            with st.spinner(
                "Analyzing video and generating detection output..."
            ):

                output_bytes, statistics, frame_count = process_video(
                    uploaded_file,
                    target_inference_fps,
                )

            st.session_state["video_output"] = output_bytes
            st.session_state["video_statistics"] = statistics
            st.session_state["video_frame_count"] = frame_count

            st.success("Video processing completed successfully!")

            st.rerun()

        except Exception as error:

            st.error(f"Video processing failed: {error}")
            st.exception(error)

    # -----------------------------------------------------
    # DETECTION STATISTICS
    # -----------------------------------------------------

    if "video_output" in st.session_state:

        st.divider()

        st.markdown("### Detection Statistics")

        statistics = st.session_state["video_statistics"]
        frame_count = st.session_state["video_frame_count"]

        st.metric(
            "Total Frames Processed",
            f"{frame_count:,}",
        )

        col1, col2, col3, col4 = st.columns(4)

        col1.metric(
            "With Mask",
            f"{statistics['with_mask']:,}",
        )

        col2.metric(
            "Improper Mask",
            f"{statistics['improper_mask']:,}",
        )

        col3.metric(
            "Without Mask",
            f"{statistics['without_mask']:,}",
        )

        col4.metric(
            "Uncertain",
            f"{statistics['uncertain']:,}",
        )

        st.caption(
            "These statistics count face detections across video frames, "
            "not unique individuals. They reflect the classifications "
            "used for the processed video."
        )

        st.info(
            "The processed video is encoded in H.264 format "
            "for browser compatibility."
        )
