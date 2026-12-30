
from pathlib import Path

import tensorflow as tf
import matplotlib.pyplot as plt
import pandas as pd

from src.dataset_loader import get_datasets
from src.model import build_model, compile_model


# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

ROOT_DIR = Path(__file__).resolve().parents[1]

MODEL_DIR = ROOT_DIR / "models"
GRAPH_DIR = ROOT_DIR / "outputs" / "graphs"

MODEL_DIR.mkdir(parents=True, exist_ok=True)
GRAPH_DIR.mkdir(parents=True, exist_ok=True)

PHASE1_EPOCHS = 15
PHASE2_EPOCHS = 10

INITIAL_LR = 0.001
FINE_TUNE_LR = 0.00001

FINE_TUNE_LAYERS = 30

PHASE1_MODEL = MODEL_DIR / "phase1_best.keras"
PHASE2_MODEL = MODEL_DIR / "phase2_best.keras"

FINAL_MODEL = MODEL_DIR / "mask_classifier.keras"


# --------------------------------------------------
# CALLBACKS
# --------------------------------------------------

def get_callbacks(checkpoint_path):

    return [
        tf.keras.callbacks.ModelCheckpoint(
            filepath=str(checkpoint_path),
            monitor="val_loss",
            save_best_only=True,
            mode="min",
            verbose=1
        ),

        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss",
            patience=5,
            restore_best_weights=True,
            mode="min",
            verbose=1
        ),

        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.2,
            patience=2,
            min_lr=1e-7,
            mode="min",
            verbose=1
        )
    ]


# --------------------------------------------------
# PHASE 1: TRAIN CLASSIFICATION HEAD
# --------------------------------------------------

def train_phase1(
    model,
    train_ds,
    val_ds,
    class_weights
):

    print("\n========== PHASE 1 ==========")
    print("Training classification head...")
    print("MobileNetV2 backbone: FROZEN")

    model = compile_model(
        model,
        learning_rate=INITIAL_LR
    )

    history = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=PHASE1_EPOCHS,
        class_weight=class_weights,
        callbacks=get_callbacks(PHASE1_MODEL),
        verbose=1
    )

    return model, history


# --------------------------------------------------
# PHASE 2: FINE-TUNE MOBILENETV2
# --------------------------------------------------

def train_phase2(
    model,
    base_model,
    train_ds,
    val_ds,
    class_weights
):

    print("\n========== PHASE 2 ==========")
    print("Fine-tuning MobileNetV2...")

    # Unfreeze the backbone
    base_model.trainable = True

    # Freeze all except the last selected layers
    freeze_until = max(
        0,
        len(base_model.layers) - FINE_TUNE_LAYERS
    )

    for index, layer in enumerate(base_model.layers):

        if isinstance(
            layer,
            tf.keras.layers.BatchNormalization
        ):
            layer.trainable = False

        else:
            layer.trainable = index >= freeze_until

    trainable_count = sum(
        layer.trainable
        for layer in base_model.layers
    )

    print(
        f"Trainable backbone layers: {trainable_count}"
    )

    # Recompile with a smaller learning rate
    model = compile_model(
        model,
        learning_rate=FINE_TUNE_LR
    )

    history = model.fit(
        train_ds,
        validation_data=val_ds,
        initial_epoch=0,
        epochs=PHASE2_EPOCHS,
        class_weight=class_weights,
        callbacks=get_callbacks(PHASE2_MODEL),
        verbose=1
    )

    return model, history


# --------------------------------------------------
# SELECT BEST MODEL USING VALIDATION LOSS
# --------------------------------------------------

def select_best_model(val_ds):

    print("\n========== MODEL SELECTION ==========")

    candidates = []

    for model_path in [PHASE1_MODEL, PHASE2_MODEL]:

        if not model_path.exists():
            continue

        candidate = tf.keras.models.load_model(
            model_path
        )

        results = candidate.evaluate(
            val_ds,
            verbose=0,
            return_dict=True
        )

        val_loss = results["loss"]
        val_accuracy = results["accuracy"]

        print(f"\nModel: {model_path.name}")
        print(f"Validation loss: {val_loss:.4f}")
        print(f"Validation accuracy: {val_accuracy:.4f}")

        candidates.append(
            (val_loss, model_path)
        )

    if not candidates:
        raise RuntimeError(
            "No trained model checkpoints found."
        )

    best_loss, best_path = min(
        candidates,
        key=lambda item: item[0]
    )

    best_model = tf.keras.models.load_model(
        best_path
    )

    best_model.save(FINAL_MODEL)

    print("\nBest model:", best_path.name)
    print("Best validation loss:", best_loss)
    print("Final model saved:", FINAL_MODEL)

    return best_model


# --------------------------------------------------
# COMBINE TRAINING HISTORY
# --------------------------------------------------

def save_training_history(
    history1,
    history2
):

    history_data = {}

    for key in history1.history:

        history_data[key] = (
            history1.history[key]
            + history2.history.get(key, [])
        )

    df = pd.DataFrame(history_data)

    history_path = GRAPH_DIR / "training_history.csv"

    df.to_csv(
        history_path,
        index=False
    )

    return df


# --------------------------------------------------
# VISUALIZE TRAINING
# --------------------------------------------------

def plot_training_history(df):

    # Accuracy graph
    plt.figure(figsize=(9, 5))

    plt.plot(
        df["accuracy"],
        label="Training Accuracy"
    )

    plt.plot(
        df["val_accuracy"],
        label="Validation Accuracy"
    )

    plt.title("Model Accuracy")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.legend()
    plt.grid(True)

    plt.tight_layout()

    plt.savefig(
        GRAPH_DIR / "accuracy.png",
        dpi=300
    )

    plt.close()

    # Loss graph
    plt.figure(figsize=(9, 5))

    plt.plot(
        df["loss"],
        label="Training Loss"
    )

    plt.plot(
        df["val_loss"],
        label="Validation Loss"
    )

    plt.title("Model Loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.legend()
    plt.grid(True)

    plt.tight_layout()

    plt.savefig(
        GRAPH_DIR / "loss.png",
        dpi=300
    )

    plt.close()

    print("\nTraining graphs saved successfully!")


# --------------------------------------------------
# MAIN
# --------------------------------------------------

def main():

    print("\n================================")
    print(" FACE MASK DETECTION TRAINING")
    print("================================")

    # Load datasets
    train_ds, val_ds, test_ds, class_weights = (
        get_datasets()
    )

    # Build model
    print("\nBuilding MobileNetV2 model...")

    model, base_model = build_model(
        train_base=False
    )

    # Phase 1
    model, history1 = train_phase1(
        model,
        train_ds,
        val_ds,
        class_weights
    )

    # Phase 2
    model, history2 = train_phase2(
        model,
        base_model,
        train_ds,
        val_ds,
        class_weights
    )

    # Save training history
    df = save_training_history(
        history1,
        history2
    )

    # Plot graphs
    plot_training_history(df)

    # Select best checkpoint
    best_model = select_best_model(val_ds)

    print("\n================================")
    print(" TRAINING COMPLETED")
    print("================================")

    print("Final model:", FINAL_MODEL)
    print("Accuracy graph:", GRAPH_DIR / "accuracy.png")
    print("Loss graph:", GRAPH_DIR / "loss.png")

    print("\nTest dataset is reserved for final evaluation.")


if __name__ == "__main__":
    main()
