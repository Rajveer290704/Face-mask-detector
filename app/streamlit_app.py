
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import streamlit as st


# ---------------------------------------------------------
# PAGE CONFIGURATION
# ---------------------------------------------------------

st.set_page_config(
    page_title="MaskVision | AI Face Mask Detection",
    page_icon="😷",
    layout="wide",
    initial_sidebar_state="expanded",
)


# ---------------------------------------------------------
# GLOBAL STYLING
# ---------------------------------------------------------

st.markdown(
    """
    <style>
    /* Main application */
    .stApp {
        background-color: #0b1120;
        color: #e5e7eb;
    }

    [data-testid="stHeader"] {
        background: rgba(11, 17, 32, 0.95);
    }

    [data-testid="stSidebar"] {
        background-color: #111827;
        border-right: 1px solid #263244;
    }

    [data-testid="stSidebar"] > div:first-child {
        padding-top: 1.5rem;
    }

    /* Sidebar branding */
    .brand {
        font-size: 25px;
        font-weight: 800;
        color: #60a5fa;
        letter-spacing: -0.7px;
        margin-bottom: 2px;
    }

    .brand-caption {
        color: #94a3b8;
        font-size: 12px;
        margin-bottom: 25px;
    }

    /* Main heading */
    .main-heading {
        font-size: 32px;
        font-weight: 800;
        color: #f8fafc;
        letter-spacing: -1px;
        margin-bottom: 4px;
    }

    .main-subheading {
        font-size: 14px;
        color: #94a3b8;
        margin-bottom: 25px;
    }

    /* Hero section */
    .hero {
        background: linear-gradient(120deg, #172554, #172033 70%);
        border: 1px solid #263d69;
        border-radius: 16px;
        padding: 28px;
        margin-bottom: 25px;
    }

    .hero-label {
        color: #93c5fd;
        font-size: 12px;
        font-weight: 700;
        letter-spacing: 1.5px;
        text-transform: uppercase;
    }

    .hero-title {
        color: #ffffff;
        font-size: 29px;
        font-weight: 800;
        margin: 10px 0;
    }

    .hero-description {
        color: #cbd5e1;
        font-size: 14px;
        line-height: 1.7;
        max-width: 750px;
    }

    /* Feature cards */
    .feature-card {
        background: #151f31;
        border: 1px solid #28364b;
        border-radius: 13px;
        padding: 20px;
        min-height: 155px;
        margin-bottom: 12px;
    }

    .feature-icon {
        font-size: 27px;
        margin-bottom: 12px;
    }

    .feature-title {
        color: #f8fafc;
        font-size: 17px;
        font-weight: 700;
        margin-bottom: 7px;
    }

    .feature-description {
        color: #9caec4;
        font-size: 13px;
        line-height: 1.6;
    }

    /* Section headings */
    .section-heading {
        color: #f1f5f9;
        font-size: 20px;
        font-weight: 750;
        margin-top: 24px;
        margin-bottom: 14px;
    }

    /* Metrics */
    [data-testid="stMetric"] {
        background: #151f31;
        border: 1px solid #28364b;
        border-radius: 12px;
        padding: 17px;
    }

    [data-testid="stMetricLabel"] {
        color: #9caec4;
    }

    [data-testid="stMetricValue"] {
        color: #f8fafc;
    }

    /* Buttons */
    .stButton > button {
        border-radius: 9px;
        font-weight: 650;
        min-height: 42px;
    }

    /* File uploader */
    [data-testid="stFileUploader"] {
        background: #151f31;
        border: 1px dashed #40516b;
        border-radius: 12px;
        padding: 12px;
    }

    /* Dividers */
    hr {
        border-color: #263244;
    }

    /* Footer */
    .app-footer {
        color: #64748b;
        font-size: 12px;
        text-align: center;
        padding: 25px 0 10px 0;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# ---------------------------------------------------------
# SIDEBAR
# ---------------------------------------------------------

with st.sidebar:

    st.markdown(
        """
        <div class="brand">😷 MaskVision</div>
        <div class="brand-caption">
            AI-Powered Computer Vision Platform
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.divider()

    st.markdown("##### APPLICATION MENU")

    page = st.radio(
        "Navigation",
        [
            "Dashboard",
            "Image Detection",
            "Live Webcam",
            "Video Detection",
            "Analytics",
        ],
        label_visibility="collapsed",
    )

    st.divider()

    st.markdown("##### MODEL INFORMATION")

    st.markdown(
        """
        <div style="font-size:13px; color:#cbd5e1; line-height:2;">
            <b>Architecture:</b> MobileNetV2<br>
            <b>Face Detector:</b> YuNet<br>
            <b>Input Size:</b> 224 × 224<br>
            <b>Classes:</b> 3
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.divider()

    st.caption("MaskVision · Face Mask Detection")
    st.caption("Built with Python, OpenCV and TensorFlow")


# ---------------------------------------------------------
# PAGE HEADER
# ---------------------------------------------------------

page_descriptions = {
    "Dashboard": "Monitor the project and explore its detection capabilities.",
    "Image Detection": "Analyze uploaded images and identify mask usage.",
    "Live Webcam": "Perform real-time face detection and mask classification.",
    "Video Detection": "Process recorded videos and inspect detection results.",
    "Analytics": "Explore the trained model's evaluation performance.",
}

st.markdown(
    f"""
    <div class="main-heading">{page}</div>
    <div class="main-subheading">
        {page_descriptions[page]}
    </div>
    """,
    unsafe_allow_html=True,
)


# ---------------------------------------------------------
# DASHBOARD
# ---------------------------------------------------------

if page == "Dashboard":

    st.markdown(
        """
        <div class="hero">
            <div class="hero-label">Computer Vision Project</div>
            <div class="hero-title">
                Intelligent Face Mask Detection
            </div>
            <div class="hero-description">
                An AI-powered application that detects human faces
                and identifies whether a person is wearing a mask
                correctly, incorrectly, or not wearing one.
                Analyze images, monitor live webcam feeds, and
                process recorded videos using a trained deep
                learning model.
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown(
        '<div class="section-heading">Model Overview</div>',
        unsafe_allow_html=True,
    )

    col1, col2, col3, col4 = st.columns(4)

    col1.metric("Test Accuracy", "88.23%")
    col2.metric("Detection Classes", "3")
    col3.metric("Input Resolution", "224 × 224")
    col4.metric("Test Samples", "603")

    st.markdown(
        '<div class="section-heading">Detection Capabilities</div>',
        unsafe_allow_html=True,
    )

    col1, col2 = st.columns(2)

    with col1:
        st.markdown(
            """
            <div class="feature-card">
                <div class="feature-icon">🖼️</div>
                <div class="feature-title">Image Detection</div>
                <div class="feature-description">
                    Upload an image and detect multiple faces.
                    View bounding boxes, classification labels,
                    and confidence scores.
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.markdown(
            """
            <div class="feature-card">
                <div class="feature-icon">🎥</div>
                <div class="feature-title">Video Detection</div>
                <div class="feature-description">
                    Process recorded videos, visualize mask
                    classifications, and play or download
                    the processed output.
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with col2:
        st.markdown(
            """
            <div class="feature-card">
                <div class="feature-icon">📷</div>
                <div class="feature-title">Live Webcam</div>
                <div class="feature-description">
                    Detect faces in a live camera feed.
                    Display bounding boxes and continuously
                    update mask classifications.
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.markdown(
            """
            <div class="feature-card">
                <div class="feature-icon">📊</div>
                <div class="feature-title">Model Analytics</div>
                <div class="feature-description">
                    Examine accuracy, precision, recall,
                    F1-score, class-wise performance,
                    and the confusion matrix.
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown(
        '<div class="section-heading">Classification Categories</div>',
        unsafe_allow_html=True,
    )

    col1, col2, col3 = st.columns(3)

    with col1:
        st.success("WITH MASK")
        st.caption("Face detected with a properly worn mask.")

    with col2:
        st.warning("IMPROPER MASK")
        st.caption("Mask detected but worn incorrectly.")

    with col3:
        st.error("WITHOUT MASK")
        st.caption("Face detected without a mask.")

    st.info(
        "Select a detection module from the sidebar to get started."
    )


# ---------------------------------------------------------
# IMAGE DETECTION
# ---------------------------------------------------------

elif page == "Image Detection":

    from app.components.image_detection import show_image_detection

    show_image_detection()


# ---------------------------------------------------------
# LIVE WEBCAM
# ---------------------------------------------------------

elif page == "Live Webcam":

    from app.components.webcam import show_webcam

    show_webcam()


# ---------------------------------------------------------
# VIDEO DETECTION
# ---------------------------------------------------------

elif page == "Video Detection":

    from app.components.video_detection import show_video_detection

    show_video_detection()


# ---------------------------------------------------------
# ANALYTICS
# ---------------------------------------------------------

elif page == "Analytics":

    from app.components.analytics import show_analytics

    show_analytics()


# ---------------------------------------------------------
# FOOTER
# ---------------------------------------------------------

st.markdown(
    """
    <div class="app-footer">
        MaskVision · AI Face Mask Detection System<br>
        Powered by TensorFlow · MobileNetV2 · OpenCV · YuNet
    </div>
    """,
    unsafe_allow_html=True,
)
