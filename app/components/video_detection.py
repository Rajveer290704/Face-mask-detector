
import tempfile
from pathlib import Path

import cv2
import streamlit as st
import subprocess
import imageio_ffmpeg

from src.face_detector import FaceDetector
from src.predictor import MaskPredictor
from src.prediction_smoother import PredictionSmoother
from src.visualization import DetectionVisualizer


@st.cache_resource
def load_video_models():
    return FaceDetector(), MaskPredictor()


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

                # Detect faces in every frame.
                faces = detector.detect_faces(frame)

                # Run AI classification at the configured frequency.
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

                # Reuse the latest classifications.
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
                        f"Processed {frame_count} / {total_frames} frames"
                    )

        finally:
            capture.release()
            writer.release()

        if frame_count == 0 or not intermediate_path.exists():
            raise RuntimeError("No video frames were processed.")

        # Convert processed video to browser-compatible H.264.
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

        status.write("Converting output to browser-compatible H.264...")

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
        status.success("Video processing and conversion completed!")

    return output_bytes, statistics, frame_count




def show_video_detection():

    st.subheader("Video-Based Face Mask Detection")

    st.write(
        "Upload a video to detect faces and classify their mask status."
    )

    uploaded_file = st.file_uploader(
        "Upload a video",
        type=["mp4", "avi", "mov", "mkv"],
        key="video_uploader",
    )

    if uploaded_file is None:
        st.info("Upload a video to begin detection.")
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

    st.divider()

    # Display the processed video in the original preview location
    # whenever processing has completed.
    if "video_output" in st.session_state:

        st.subheader("Processed Video")

        st.video(
            st.session_state["video_output"],
            format="video/mp4",
        )

        st.download_button(
            label="Download Processed Video",
            data=st.session_state["video_output"],
            file_name="mask_detection_output.mp4",
            mime="video/mp4",
        )

    else:

        st.subheader("Original Video Preview")

        st.video(uploaded_file.getvalue())

    st.divider()

    target_inference_fps = st.slider(
        "AI classification frequency (FPS)",
        min_value=1,
        max_value=15,
        value=5,
        step=1,
    )

    if st.button(
        "Start Video Detection",
        type="primary",
    ):

        try:

            with st.spinner("Processing video..."):

                output_bytes, statistics, frame_count = process_video(
                    uploaded_file,
                    target_inference_fps,
                )

            st.session_state["video_output"] = output_bytes
            st.session_state["video_statistics"] = statistics
            st.session_state["video_frame_count"] = frame_count

            st.success("Video processing completed successfully!")

            # Refresh the page so the processed video appears
            # in the same preview location.
            st.rerun()

        except Exception as error:

            st.error(f"Video processing failed: {error}")
            st.exception(error)

    if "video_output" in st.session_state:

        st.divider()

        st.subheader("Detection Statistics")

        statistics = st.session_state["video_statistics"]
        frame_count = st.session_state["video_frame_count"]

        st.metric("Frames Processed", frame_count)

        col1, col2, col3, col4 = st.columns(4)

        col1.metric("With Mask", statistics["with_mask"])
        col2.metric("Improper Mask", statistics["improper_mask"])
        col3.metric("Without Mask", statistics["without_mask"])
        col4.metric("Uncertain", statistics["uncertain"])

        st.caption(
            "Statistics count face detections across video frames, "
            "not unique individuals."
        )

