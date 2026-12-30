import xml.etree.ElementTree as ET
from pathlib import Path
import random
import shutil

import cv2
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit


# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

ROOT_DIR = Path(__file__).resolve().parents[1]

IMAGE_DIR = ROOT_DIR / "dataset" / "raw" / "images"
ANNOTATION_DIR = ROOT_DIR / "dataset" / "raw" / "annotations"
PROCESSED_DIR = ROOT_DIR / "dataset" / "processed"

PADDING_RATIO = 0.10
RANDOM_STATE = 42

CLASS_MAPPING = {
    "with_mask": "with_mask",
    "mask_weared_incorrect": "improper_mask",
    "without_mask": "without_mask",
}

CLASSES = [
    "with_mask",
    "improper_mask",
    "without_mask",
]


# --------------------------------------------------
# HELPER: FIND CORRESPONDING IMAGE
# --------------------------------------------------

def find_image(filename):
    image_path = IMAGE_DIR / filename

    if image_path.exists():
        return image_path

    # Fallback: search by filename stem
    matches = list(IMAGE_DIR.glob(Path(filename).stem + ".*"))

    return matches[0] if matches else None


# --------------------------------------------------
# STEP 1: EXTRACT FACE CROPS
# --------------------------------------------------

def extract_faces():

    samples = []

    for xml_file in sorted(ANNOTATION_DIR.glob("*.xml")):

        try:
            tree = ET.parse(xml_file)
            root = tree.getroot()

        except ET.ParseError:
            print(f"Invalid XML: {xml_file.name}")
            continue

        filename = root.findtext("filename")

        if not filename:
            print(f"Missing filename: {xml_file.name}")
            continue

        image_path = find_image(filename)

        if image_path is None:
            print(f"Image missing: {filename}")
            continue

        image = cv2.imread(str(image_path))

        if image is None:
            print(f"Unable to read: {image_path}")
            continue

        height, width = image.shape[:2]

        for index, obj in enumerate(root.findall("object")):

            original_label = obj.findtext("name")

            if original_label not in CLASS_MAPPING:
                continue

            class_name = CLASS_MAPPING[original_label]

            bbox = obj.find("bndbox")

            if bbox is None:
                continue

            try:
                xmin = int(float(bbox.findtext("xmin")))
                ymin = int(float(bbox.findtext("ymin")))
                xmax = int(float(bbox.findtext("xmax")))
                ymax = int(float(bbox.findtext("ymax")))

            except (TypeError, ValueError):
                continue

            # Add 10% padding
            box_width = xmax - xmin
            box_height = ymax - ymin

            if box_width <= 0 or box_height <= 0:
                continue

            pad_x = int(box_width * PADDING_RATIO)
            pad_y = int(box_height * PADDING_RATIO)

            xmin = max(0, xmin - pad_x)
            ymin = max(0, ymin - pad_y)
            xmax = min(width, xmax + pad_x)
            ymax = min(height, ymax + pad_y)

            # Crop individual face
            face = image[ymin:ymax, xmin:xmax]

            if face.size == 0:
                continue

            # Unique filename
            crop_name = (
                f"{image_path.stem}_face_{index}_{class_name}.jpg"
            )

            output_path = PROCESSED_DIR / "all_faces" / class_name
            output_path.mkdir(parents=True, exist_ok=True)

            crop_path = output_path / crop_name

            success = cv2.imwrite(str(crop_path), face)

            if not success:
                continue

            samples.append({
                "crop_path": str(crop_path.relative_to(ROOT_DIR)),
                "class_name": class_name,
                "source_image": image_path.name,
                "original_label": original_label,
            })

    return pd.DataFrame(samples)


# --------------------------------------------------
# STEP 2: GROUP-WISE TRAIN / VALIDATION / TEST SPLIT
# --------------------------------------------------

def split_dataset(df):

    # First: 70% train, 30% temporary
    splitter_1 = GroupShuffleSplit(
        n_splits=1,
        test_size=0.30,
        random_state=RANDOM_STATE
    )

    train_idx, temp_idx = next(
        splitter_1.split(
            df,
            groups=df["source_image"]
        )
    )

    train_df = df.iloc[train_idx].copy()
    temp_df = df.iloc[temp_idx].copy()

    # Second: Divide remaining 30% equally
    splitter_2 = GroupShuffleSplit(
        n_splits=1,
        test_size=0.50,
        random_state=RANDOM_STATE
    )

    val_idx, test_idx = next(
        splitter_2.split(
            temp_df,
            groups=temp_df["source_image"]
        )
    )

    val_df = temp_df.iloc[val_idx].copy()
    test_df = temp_df.iloc[test_idx].copy()

    train_df["split"] = "train"
    val_df["split"] = "val"
    test_df["split"] = "test"

    return pd.concat(
        [train_df, val_df, test_df],
        ignore_index=True
    )


# --------------------------------------------------
# STEP 3: MOVE CROPS INTO FINAL CLASS FOLDERS
# --------------------------------------------------

def organize_dataset(df):

    for split in ["train", "val", "test"]:
        for class_name in CLASSES:

            folder = PROCESSED_DIR / split / class_name
            folder.mkdir(parents=True, exist_ok=True)

    for idx, row in df.iterrows():

        source = ROOT_DIR / row["crop_path"]

        destination = (
            PROCESSED_DIR
            / row["split"]
            / row["class_name"]
            / source.name
        )

        shutil.copy2(source, destination)

        df.at[idx, "final_path"] = str(
        destination.relative_to(ROOT_DIR)
        )

    return df


# --------------------------------------------------
# STEP 4: DISPLAY STATISTICS
# --------------------------------------------------

def display_statistics(df):

    print("\n========== DATASET STATISTICS ==========")

    print("\nSplit distribution:")

    print(
        df.groupby(["split", "class_name"])
        .size()
        .unstack(fill_value=0)
    )

    print("\nTotal samples:", len(df))

    print("\nUnique original images:")

    print(
        df.groupby("split")["source_image"].nunique()
    )


# --------------------------------------------------
# MAIN
# --------------------------------------------------

def main():

    print("Starting face extraction...")

    df = extract_faces()

    if df.empty:
        raise RuntimeError(
            "No face crops extracted. Check image and XML paths."
        )

    print(f"\nExtracted faces: {len(df)}")

    print("\nCreating group-wise dataset split...")

    df = split_dataset(df)

    print("\nOrganizing dataset...")

    df = organize_dataset(df)

    # Save dataset manifest
    manifest_path = PROCESSED_DIR / "dataset_manifest.csv"

    df.to_csv(manifest_path, index=False)

    display_statistics(df)

    print("\nManifest saved:", manifest_path)

    print("\nDataset preprocessing completed!")


if __name__ == "__main__":
    main()
