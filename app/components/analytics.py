
from pathlib import Path

import streamlit as st
import pandas as pd


# --------------------------------------------------
# PROJECT PATHS
# --------------------------------------------------

ROOT_DIR = Path(__file__).resolve().parents[2]
CONFUSION_MATRIX_PATH = ROOT_DIR / "outputs" / "confusion_matrix.png"


# --------------------------------------------------
# ACTUAL MODEL EVALUATION RESULTS
# --------------------------------------------------

OVERALL_METRICS = {
    "accuracy": 88.23,
    "loss": 0.3229,
    "macro_precision": 68.20,
    "macro_recall": 79.51,
    "macro_f1": 71.93,
    "weighted_precision": 91.07,
    "weighted_recall": 88.23,
    "weighted_f1": 89.10,
    "total_samples": 603,
    "incorrect_predictions": 71,
}

CLASS_METRICS = {
    "with_mask": {
        "precision": 97.67,
        "recall": 86.90,
        "f1_score": 91.97,
        "support": 435,
    },
    "improper_mask": {
        "precision": 28.12,
        "recall": 56.25,
        "f1_score": 37.50,
        "support": 16,
    },
    "without_mask": {
        "precision": 78.80,
        "recall": 95.39,
        "f1_score": 86.31,
        "support": 152,
    },
}

CLASS_LABELS = {
    "with_mask": "With Mask",
    "improper_mask": "Improper Mask",
    "without_mask": "Without Mask",
}


# --------------------------------------------------
# STYLING
# --------------------------------------------------

def apply_analytics_styles():
    st.markdown(
        """
        <style>
        .analytics-header {
            font-size: 30px;
            font-weight: 750;
            color: #F1F5F9;
            margin-bottom: 5px;
        }

        .analytics-subtitle {
            color: #94A3B8;
            font-size: 14px;
            margin-bottom: 25px;
        }

        .analytics-section {
            font-size: 21px;
            font-weight: 700;
            color: #E2E8F0;
            margin-top: 24px;
            margin-bottom: 12px;
        }

        .analytics-note {
            background: #172033;
            border: 1px solid #29364D;
            border-radius: 10px;
            padding: 14px 16px;
            color: #CBD5E1;
            font-size: 14px;
            margin-top: 12px;
        }

        .class-card {
            background: #172033;
            border: 1px solid #29364D;
            border-radius: 12px;
            padding: 16px;
            margin-bottom: 10px;
        }

        .class-card-title {
            color: #E2E8F0;
            font-size: 16px;
            font-weight: 700;
            margin-bottom: 8px;
        }

        .class-card-value {
            color: #F8FAFC;
            font-size: 24px;
            font-weight: 750;
        }

        .class-card-label {
            color: #94A3B8;
            font-size: 12px;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


# --------------------------------------------------
# HEADER
# --------------------------------------------------

def show_header():
    st.markdown(
        '<div class="analytics-header">Model Analytics</div>',
        unsafe_allow_html=True,
    )

    st.markdown(
        """
        <div class="analytics-subtitle">
            Detailed performance evaluation of the Face Mask Detection
            model using the held-out test dataset.
        </div>
        """,
        unsafe_allow_html=True,
    )


# --------------------------------------------------
# OVERALL PERFORMANCE
# --------------------------------------------------

def show_overall_metrics():
    st.markdown(
        '<div class="analytics-section">Performance Overview</div>',
        unsafe_allow_html=True,
    )

    metrics = [
        ("Test Accuracy", f'{OVERALL_METRICS["accuracy"]:.2f}%', "Correct predictions"),
        ("Test Loss", f'{OVERALL_METRICS["loss"]:.4f}', "Categorical loss"),
        ("Macro F1-Score", f'{OVERALL_METRICS["macro_f1"]:.2f}%', "Equal class weighting"),
        ("Weighted F1-Score", f'{OVERALL_METRICS["weighted_f1"]:.2f}%', "Support-based weighting"),
    ]

    columns = st.columns(4)

    for column, (label, value, help_text) in zip(columns, metrics):
        with column:
            st.metric(label, value, help=help_text)

    columns = st.columns(2)

    with columns[0]:
        st.metric(
            "Test Samples",
            OVERALL_METRICS["total_samples"],
        )

    with columns[1]:
        st.metric(
            "Incorrect Predictions",
            OVERALL_METRICS["incorrect_predictions"],
        )


# --------------------------------------------------
# CLASS-WISE PERFORMANCE
# --------------------------------------------------

def get_class_dataframe():
    records = []

    for class_name, values in CLASS_METRICS.items():
        records.append({
            "Class": CLASS_LABELS[class_name],
            "Precision": values["precision"],
            "Recall": values["recall"],
            "F1-Score": values["f1_score"],
            "Test Samples": values["support"],
        })

    return pd.DataFrame(records)


def show_class_performance():
    st.markdown(
        '<div class="analytics-section">Class-wise Performance</div>',
        unsafe_allow_html=True,
    )

    df = get_class_dataframe()

    st.dataframe(
        df,
        use_container_width=True,
        hide_index=True,
        column_config={
            "Precision": st.column_config.ProgressColumn(
                "Precision",
                min_value=0,
                max_value=100,
                format="%.2f%%",
            ),
            "Recall": st.column_config.ProgressColumn(
                "Recall",
                min_value=0,
                max_value=100,
                format="%.2f%%",
            ),
            "F1-Score": st.column_config.ProgressColumn(
                "F1-Score",
                min_value=0,
                max_value=100,
                format="%.2f%%",
            ),
        },
    )

    st.markdown("#### Metric Comparison")

    chart_df = df.set_index("Class")[
        ["Precision", "Recall", "F1-Score"]
    ]

    st.bar_chart(
        chart_df,
        y=["Precision", "Recall", "F1-Score"],
        use_container_width=True,
    )


# --------------------------------------------------
# CONFUSION MATRIX
# --------------------------------------------------

def show_confusion_matrix():
    st.markdown(
        '<div class="analytics-section">Confusion Matrix</div>',
        unsafe_allow_html=True,
    )

    if CONFUSION_MATRIX_PATH.exists():
        st.image(
            str(CONFUSION_MATRIX_PATH),
            caption="Confusion Matrix - Test Dataset",
            use_container_width=True,
        )

        st.caption(
            "The confusion matrix compares actual class labels "
            "against the model's predicted labels."
        )
    else:
        st.warning(
            "Confusion matrix image was not found at "
            f"`{CONFUSION_MATRIX_PATH}`. "
            "Run the evaluation script to generate it."
        )


# --------------------------------------------------
# DATASET DISTRIBUTION
# --------------------------------------------------

def show_dataset_distribution():
    st.markdown(
        '<div class="analytics-section">Test Dataset Distribution</div>',
        unsafe_allow_html=True,
    )

    distribution = pd.DataFrame({
        "Class": [
            "With Mask",
            "Improper Mask",
            "Without Mask",
        ],
        "Samples": [435, 16, 152],
    })

    total = distribution["Samples"].sum()

    distribution["Percentage"] = (
        distribution["Samples"] / total * 100
    )

    col1, col2 = st.columns([1.4, 1])

    with col1:
        chart_df = distribution.set_index("Class")[["Samples"]]

        st.bar_chart(
            chart_df,
            use_container_width=True,
        )

    with col2:
        st.markdown("#### Class Distribution")

        for _, row in distribution.iterrows():
            st.write(
                f"**{row['Class']}** — "
                f"{int(row['Samples'])} samples "
                f"({row['Percentage']:.2f}%)"
            )

            st.progress(
                float(row["Percentage"] / 100)
            )

        st.caption(f"Total test images: {total}")


# --------------------------------------------------
# MODEL INSIGHTS
# --------------------------------------------------

def show_model_insights():
    st.markdown(
        '<div class="analytics-section">Model Insights</div>',
        unsafe_allow_html=True,
    )

    st.markdown(
        """
        <div class="analytics-note">
            <strong>Strong performance — With Mask</strong><br>
            The model achieves 97.67% precision and 91.97% F1-score
            for faces wearing masks.
        </div>

        <div class="analytics-note">
            <strong>High recall — Without Mask</strong><br>
            The model achieves 95.39% recall for faces without masks,
            indicating that it identifies most of these test examples.
        </div>

        <div class="analytics-note">
            <strong>Improvement area — Improper Mask</strong><br>
            This class achieves a 37.50% F1-score. Its test support
            is only 16 samples, compared with 435 for With Mask.
            More representative training examples and further
            evaluation are needed to improve reliability.
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.caption(
        "These insights are based on the recorded test evaluation. "
        "The test set should remain separate from model tuning."
    )


# --------------------------------------------------
# MAIN ANALYTICS PAGE
# --------------------------------------------------

def show_analytics():
    apply_analytics_styles()
    show_header()

    show_overall_metrics()

    st.divider()
    show_class_performance()

    st.divider()
    show_confusion_matrix()

    st.divider()
    show_dataset_distribution()

    st.divider()
    show_model_insights()

    st.divider()

    st.caption(
        "MaskVision | MobileNetV2 | YuNet Face Detector | "
        "Evaluation on held-out test dataset"
    )


# Support both common Streamlit page entry names.
def main():
    show_analytics()


if __name__ == "__main__":
    main()
