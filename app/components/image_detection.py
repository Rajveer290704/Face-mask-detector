
import cv2
import numpy as np
import streamlit as st

from PIL import Image

from src.face_detector import FaceDetector
from src.predictor import MaskPredictor
from src.visualization import DetectionVisualizer


# ---------------------------------------------------------
# MODEL LOADING
# ---------------------------------------------------------

@st.cache_resource
def load_detection_models():
    detector = FaceDetector()
    predictor = MaskPredictor()
    visualizer = DetectionVisualizer()

    return detector, predictor, visualizer


# ---------------------------------------------------------
# CLASS CONFIGURATION
# ---------------------------------------------------------

CLASS_CONFIG = {
    "with_mask": {
        "label": "With Mask",
        "color": "#22c55e",
        "icon": "🟢",
    },
    "improper_mask": {
        "label": "Improper Mask",
        "color": "#f59e0b",
        "icon": "🟠",
    },
    "without_mask": {
        "label": "Without Mask",
        "color": "#ef4444",
        "icon": "🔴",
    },
    "uncertain": {
        "label": "Uncertain",
        "color": "#94a3b8",
        "icon": "⚪",
    },
}


# ---------------------------------------------------------
# HELPER FUNCTIONS
# ---------------------------------------------------------

def get_class_config(class_name):

    return CLASS_CONFIG.get(
        class_name,
        CLASS_CONFIG["uncertain"],
    )


def display_detection_card(index, result):

    class_name = result["class_name"]
    confidence = result["confidence"] * 100

    config = get_class_config(class_name)

    st.markdown(
        f"""
        <div style="
            background:#151f31;
            border:1px solid #28364b;
            border-left:4px solid {config['color']};
            border-radius:10px;
            padding:15px;
            margin-bottom:10px;
        ">
            <div style="
                display:flex;
                justify-content:space-between;
                align-items:center;
            ">
                <span style="color:#f8fafc;font-weight:700;">
                    Face {index}
                </span>
                <span style="
                    color:{config['color']};
                    font-weight:700;
                ">
                    {config['icon']} {config['label']}
                </span>
            </div>
            <div style="
                color:#94a3b8;
                font-size:13px;
                margin-top:9px;
            ">
                Classification confidence: {confidence:.2f}%
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.progress(
        min(max(float(result["confidence"]), 0.0), 1.0),
        text=f"Confidence: {confidence:.2f}%",
    )


# ---------------------------------------------------------
# MAIN IMAGE DETECTION PAGE
# ---------------------------------------------------------

def show_image_detection():

    st.markdown(
        "Upload an image to identify faces and classify mask usage."
    )

    st.divider()

    # Upload section.
    uploaded_file = st.file_uploader(
        "Choose an image",
        type=["jpg", "jpeg", "png"],
        key="mask_image_uploader",
    )

    if uploaded_file is None:

        st.info(
            "Upload a JPG, JPEG, or PNG image to start detection."
        )

        st.markdown(
            """
            <div style="
                background:#151f31;
                border:1px dashed #40516b;
                border-radius:12px;
                padding:35px;
                text-align:center;
                color:#94a3b8;
            ">
                <div style="font-size:42px;">🖼️</div>
                <div style="font-size:16px;font-weight:700;color:#e2e8f0;">
                    Image Analysis
                </div>
                <div style="font-size:13px;margin-top:8px;">
                    Upload an image containing one or more faces.
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        return

    try:

        image = Image.open(uploaded_file).convert("RGB")
        image_array = np.array(image)

    except Exception as error:

        st.error(f"Unable to read uploaded image: {error}")
        return

    # Show uploaded image.
    st.markdown("#### Uploaded Image")

    st.image(
        image_array,
        caption=uploaded_file.name,
        use_container_width=True,
    )

    st.caption(
        f"Image dimensions: {image.width} × {image.height}"
    )

    st.divider()

    # Detection button.
    if st.button(
        "🔍 Analyze Image",
        type="primary",
        use_container_width=True,
    ):

        try:

            with st.spinner(
                "Loading AI models and analyzing faces..."
            ):

                detector, predictor, visualizer = (
                    load_detection_models()
                )

                frame = cv2.cvtColor(
                    image_array,
                    cv2.COLOR_RGB2BGR,
                )

                faces = detector.detect_faces(frame)

                output_frame = frame.copy()
                results = []

                for face in faces:

                    result = predictor.predict_from_frame(
                        frame,
                        face,
                    )

                    visualizer.draw_face(
                        output_frame,
                        face,
                        result,
                    )

                    results.append(result)

                annotated_image = cv2.cvtColor(
                    output_frame,
                    cv2.COLOR_BGR2RGB,
                )

                # Store results for persistent display.
                st.session_state["image_detection_result"] = {
                    "original": image_array,
                    "annotated": annotated_image,
                    "results": results,
                    "filename": uploaded_file.name,
                }

        except Exception as error:

            st.error(f"Image detection failed: {error}")
            st.exception(error)
            return

    # Display saved results.
    detection_data = st.session_state.get(
        "image_detection_result"
    )

    if (
        detection_data is None
        or detection_data["filename"] != uploaded_file.name
    ):
        return

    results = detection_data["results"]

    st.success("Image analysis completed successfully!")

    # -----------------------------------------------------
    # IMAGE COMPARISON
    # -----------------------------------------------------

    st.markdown("### Detection Visualization")

    col1, col2 = st.columns(2)

    with col1:

        st.markdown("**Original Image**")

        st.image(
            detection_data["original"],
            use_container_width=True,
        )

    with col2:

        st.markdown("**AI Detection Output**")

        st.image(
            detection_data["annotated"],
            use_container_width=True,
        )

    st.divider()

    # -----------------------------------------------------
    # DETECTION SUMMARY
    # -----------------------------------------------------

    st.markdown("### Detection Summary")

    total_faces = len(results)

    counts = {
        "with_mask": 0,
        "improper_mask": 0,
        "without_mask": 0,
        "uncertain": 0,
    }

    for result in results:

        class_name = result["class_name"]

        if class_name in counts:
            counts[class_name] += 1

    col1, col2, col3, col4, col5 = st.columns(5)

    col1.metric("Total Faces", total_faces)
    col2.metric("With Mask", counts["with_mask"])
    col3.metric("Improper Mask", counts["improper_mask"])
    col4.metric("Without Mask", counts["without_mask"])
    col5.metric("Uncertain", counts["uncertain"])

    if total_faces == 0:

        st.warning(
            "No faces were detected. Try uploading another image "
            "with clearly visible faces."
        )

        return

    st.divider()

    # -----------------------------------------------------
    # INDIVIDUAL PREDICTIONS
    # -----------------------------------------------------

    st.markdown("### Individual Face Predictions")

    for index, result in enumerate(results, start=1):

        display_detection_card(index, result)

        with st.expander(f"View Face {index} Prediction Details"):

            st.write(
                f"**Predicted class:** "
                f"{get_class_config(result['class_name'])['label']}"
            )

            st.write(
                f"**Confidence:** "
                f"{result['confidence'] * 100:.2f}%"
            )

            st.markdown("**Class probabilities**")

            for class_name, probability in (
                result["probabilities"].items()
            ):

                label = get_class_config(class_name)["label"]

                st.progress(
                    min(max(float(probability), 0.0), 1.0),
                    text=f"{label}: {probability * 100:.2f}%",
                )
