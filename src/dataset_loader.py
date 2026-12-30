
from pathlib import Path

import numpy as np
import pandas as pd
import tensorflow as tf

from sklearn.utils.class_weight import compute_class_weight


# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

ROOT_DIR = Path(__file__).resolve().parents[1]

DATASET_DIR = ROOT_DIR / "dataset" / "processed"
MANIFEST_PATH = DATASET_DIR / "dataset_manifest.csv"

IMAGE_SIZE = (224, 224)
BATCH_SIZE = 32
RANDOM_STATE = 42

CLASS_NAMES = [
    "with_mask",
    "improper_mask",
    "without_mask",
]

AUTOTUNE = tf.data.AUTOTUNE


# --------------------------------------------------
# LOAD DATASET
# --------------------------------------------------

def load_dataset(split, shuffle=False):

    dataset_path = DATASET_DIR / split

    if not dataset_path.exists():
        raise FileNotFoundError(
            f"Dataset directory not found: {dataset_path}"
        )

    for class_name in CLASS_NAMES:
        class_dir = dataset_path / class_name

        if not class_dir.exists():
            raise FileNotFoundError(
                f"Missing class directory: {class_dir}"
            )

        if not any(class_dir.iterdir()):
            raise ValueError(
                f"No images found in: {class_dir}"
            )

    dataset = tf.keras.utils.image_dataset_from_directory(
        dataset_path,
        labels="inferred",
        label_mode="int",
        class_names=CLASS_NAMES,
        image_size=IMAGE_SIZE,
        batch_size=BATCH_SIZE,
        color_mode="rgb",
        shuffle=shuffle,
        seed=RANDOM_STATE if shuffle else None,
    )

    return dataset


# --------------------------------------------------
# OPTIMIZE DATA PIPELINE
# --------------------------------------------------

def optimize_dataset(dataset):

    dataset = dataset.prefetch(
        buffer_size=AUTOTUNE
    )

    return dataset


# --------------------------------------------------
# HANDLE CLASS IMBALANCE
# --------------------------------------------------

def calculate_class_weights():

    if not MANIFEST_PATH.exists():
        raise FileNotFoundError(
            f"Manifest not found: {MANIFEST_PATH}"
        )

    df = pd.read_csv(MANIFEST_PATH)

    train_df = df[df["split"] == "train"]

    if train_df.empty:
        raise ValueError("Training manifest is empty.")

    class_indices = {
        class_name: index
        for index, class_name in enumerate(CLASS_NAMES)
    }

    y_train = train_df["class_name"].map(class_indices)

    if y_train.isna().any():
        raise ValueError(
            "Unknown class found in dataset manifest."
        )

    present_classes = np.unique(y_train)

    if len(present_classes) != len(CLASS_NAMES):
        raise ValueError(
            "At least one class is missing from training data."
        )

    weights = compute_class_weight(
        class_weight="balanced",
        classes=np.arange(len(CLASS_NAMES)),
        y=y_train.to_numpy()
    )

    class_weights = {
        index: float(weight)
        for index, weight in enumerate(weights)
    }

    return class_weights


# --------------------------------------------------
# LOAD ALL DATASETS
# --------------------------------------------------

def get_datasets():

    print("\nLoading training dataset...")

    train_ds = load_dataset(
        "train",
        shuffle=True
    )

    print("\nLoading validation dataset...")

    val_ds = load_dataset(
        "val",
        shuffle=False
    )

    print("\nLoading testing dataset...")

    test_ds = load_dataset(
        "test",
        shuffle=False
    )

    # Optimize data pipelines
    train_ds = optimize_dataset(train_ds)
    val_ds = optimize_dataset(val_ds)
    test_ds = optimize_dataset(test_ds)

    # Calculate class weights
    class_weights = calculate_class_weights()

    print("\n========== DATASET INFORMATION ==========")

    print("Classes:", CLASS_NAMES)
    print("Image size:", IMAGE_SIZE)
    print("Batch size:", BATCH_SIZE)

    print("\nClass weights:")

    for index, weight in class_weights.items():
        print(
            f"{CLASS_NAMES[index]}: {weight:.4f}"
        )

    print("\nDataset loading completed!")

    return (
        train_ds,
        val_ds,
        test_ds,
        class_weights
    )


# --------------------------------------------------
# TEST MODULE
# --------------------------------------------------

if __name__ == "__main__":

    train_ds, val_ds, test_ds, class_weights = get_datasets()

    images, labels = next(iter(train_ds))

    print("\n========== SAMPLE BATCH ==========")

    print("Image shape:", images.shape)
    print("Label shape:", labels.shape)
    print("Image dtype:", images.dtype)

    print("\nDataset loader working successfully!")
