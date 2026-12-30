
from pathlib import Path
import shutil
import json

import numpy as np
import pandas as pd
import tensorflow as tf
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support
)

from src.dataset_loader import get_datasets, CLASS_NAMES


# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

ROOT_DIR = Path(__file__).resolve().parents[1]

MODEL_PATH = ROOT_DIR / "models" / "mask_classifier.keras"

OUTPUT_DIR = ROOT_DIR / "outputs"

GRAPH_DIR = OUTPUT_DIR / "graphs"

MISCLASSIFIED_DIR = OUTPUT_DIR / "misclassified"

TEST_DIR = ROOT_DIR / "dataset" / "processed" / "test"

for directory in [GRAPH_DIR, MISCLASSIFIED_DIR]:
    directory.mkdir(parents=True, exist_ok=True)


# --------------------------------------------------
# LOAD TRAINED MODEL
# --------------------------------------------------

def load_trained_model():

    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Trained model not found: {MODEL_PATH}"
        )

    model = tf.keras.models.load_model(
        MODEL_PATH
    )

    print("\nTrained model loaded successfully!")

    return model


# --------------------------------------------------
# GET TEST IMAGE PATHS
# --------------------------------------------------

def get_test_image_paths():

    extensions = {
        ".jpg",
        ".jpeg",
        ".png",
        ".bmp",
        ".gif"
    }

    image_paths = []

    for class_name in CLASS_NAMES:

        class_dir = TEST_DIR / class_name

        if not class_dir.exists():
            raise FileNotFoundError(
                f"Missing test class: {class_dir}"
            )

        files = sorted(
            path
            for path in class_dir.iterdir()
            if path.is_file()
            and path.suffix.lower() in extensions
        )

        image_paths.extend(files)

    return image_paths


# --------------------------------------------------
# EVALUATE MODEL
# --------------------------------------------------

def evaluate_model(model, test_ds):

    print("\n========== TEST EVALUATION ==========")

    results = model.evaluate(
        test_ds,
        verbose=1,
        return_dict=True
    )

    for metric, value in results.items():

        print(
            f"{metric}: {value:.4f}"
        )

    return results


# --------------------------------------------------
# GENERATE PREDICTIONS
# --------------------------------------------------

def generate_predictions(model, test_ds):

    y_true = []
    y_pred = []

    for images, labels in test_ds:

        predictions = model.predict(
            images,
            verbose=0
        )

        predicted_classes = np.argmax(
            predictions,
            axis=1
        )

        y_true.extend(
            labels.numpy().tolist()
        )

        y_pred.extend(
            predicted_classes.tolist()
        )

    return (
        np.array(y_true),
        np.array(y_pred)
    )


# --------------------------------------------------
# CLASSIFICATION REPORT
# --------------------------------------------------

def generate_classification_report(y_true, y_pred):

    print("\n========== CLASSIFICATION REPORT ==========")

    report = classification_report(
        y_true,
        y_pred,
        labels=list(range(len(CLASS_NAMES))),
        target_names=CLASS_NAMES,
        output_dict=True,
        zero_division=0
    )

    report_df = pd.DataFrame(report).transpose()

    print(
        report_df.round(4)
    )

    report_df.to_csv(
        OUTPUT_DIR / "classification_report.csv"
    )

    return report_df


# --------------------------------------------------
# CONFUSION MATRIX
# --------------------------------------------------

def plot_confusion_matrix(y_true, y_pred):

    cm = confusion_matrix(
        y_true,
        y_pred,
        labels=list(range(len(CLASS_NAMES)))
    )

    plt.figure(figsize=(9, 7))

    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=CLASS_NAMES,
        yticklabels=CLASS_NAMES
    )

    plt.title("Confusion Matrix")
    plt.xlabel("Predicted Label")
    plt.ylabel("Actual Label")

    plt.tight_layout()

    plt.savefig(
        OUTPUT_DIR / "confusion_matrix.png",
        dpi=300
    )

    plt.close()

    print("\nConfusion matrix saved!")


# --------------------------------------------------
# NORMALIZED CONFUSION MATRIX
# --------------------------------------------------

def plot_normalized_confusion_matrix(y_true, y_pred):

    cm = confusion_matrix(
        y_true,
        y_pred,
        labels=list(range(len(CLASS_NAMES))),
        normalize="true"
    )

    plt.figure(figsize=(9, 7))

    sns.heatmap(
        cm,
        annot=True,
        fmt=".2%",
        cmap="Greens",
        xticklabels=CLASS_NAMES,
        yticklabels=CLASS_NAMES,
        vmin=0,
        vmax=1
    )

    plt.title("Normalized Confusion Matrix")
    plt.xlabel("Predicted Label")
    plt.ylabel("Actual Label")

    plt.tight_layout()

    plt.savefig(
        OUTPUT_DIR / "normalized_confusion_matrix.png",
        dpi=300
    )

    plt.close()

    print("Normalized confusion matrix saved!")


# --------------------------------------------------
# SAVE MISCLASSIFIED IMAGES
# --------------------------------------------------

def save_misclassified_images(
    y_true,
    y_pred,
    image_paths
):

    if len(image_paths) != len(y_true):
        raise ValueError(
            "Image paths and predictions have different lengths. "
            "Check dataset ordering before copying images."
        )

    # Clear old results
    if MISCLASSIFIED_DIR.exists():
        shutil.rmtree(MISCLASSIFIED_DIR)

    MISCLASSIFIED_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    records = []

    for index, (actual, predicted) in enumerate(
        zip(y_true, y_pred)
    ):

        if actual == predicted:
            continue

        source = image_paths[index]

        true_name = CLASS_NAMES[actual]
        predicted_name = CLASS_NAMES[predicted]

        destination_dir = (
            MISCLASSIFIED_DIR
            / f"actual_{true_name}"
            / f"predicted_{predicted_name}"
        )

        destination_dir.mkdir(
            parents=True,
            exist_ok=True
        )

        destination = (
            destination_dir
            / source.name
        )

        shutil.copy2(
            source,
            destination
        )

        records.append({
            "image": source.name,
            "actual_class": true_name,
            "predicted_class": predicted_name,
            "confidence": None
        })

    df = pd.DataFrame(records)

    df.to_csv(
        OUTPUT_DIR / "misclassified_images.csv",
        index=False
    )

    print("\n========== MISCLASSIFIED IMAGES ==========")

    print("Total incorrect predictions:", len(records))

    print(
        "Misclassified images saved:",
        MISCLASSIFIED_DIR
    )

    return df


# --------------------------------------------------
# CALCULATE SUMMARY METRICS
# --------------------------------------------------

def calculate_metrics(y_true, y_pred):

    accuracy = accuracy_score(
        y_true,
        y_pred
    )

    precision, recall, f1, _ = (
        precision_recall_fscore_support(
            y_true,
            y_pred,
            average="macro",
            zero_division=0
        )
    )

    metrics = {
        "accuracy": float(accuracy),
        "macro_precision": float(precision),
        "macro_recall": float(recall),
        "macro_f1_score": float(f1)
    }

    print("\n========== FINAL METRICS ==========")

    for name, value in metrics.items():

        print(
            f"{name}: {value:.4f}"
        )

    with open(
        OUTPUT_DIR / "evaluation_metrics.json",
        "w"
    ) as file:

        json.dump(
            metrics,
            file,
            indent=4
        )

    return metrics


# --------------------------------------------------
# MAIN
# --------------------------------------------------

def main():

    print("\n================================")
    print(" FACE MASK MODEL EVALUATION")
    print("================================")

    # Load model
    model = load_trained_model()

    # Load datasets
    _, _, test_ds, _ = get_datasets()

    # Evaluate model
    evaluate_model(
        model,
        test_ds
    )

    # Generate predictions
    print("\nGenerating predictions...")

    y_true, y_pred = generate_predictions(
        model,
        test_ds
    )

    # Generate report
    generate_classification_report(
        y_true,
        y_pred
    )

    # Confusion matrices
    plot_confusion_matrix(
        y_true,
        y_pred
    )

    plot_normalized_confusion_matrix(
        y_true,
        y_pred
    )

    # Calculate metrics
    calculate_metrics(
        y_true,
        y_pred
    )

    # Misclassified image analysis
    image_paths = get_test_image_paths()

    save_misclassified_images(
        y_true,
        y_pred,
        image_paths
    )

    print("\n================================")
    print(" EVALUATION COMPLETED")
    print("================================")


if __name__ == "__main__":
    main()
