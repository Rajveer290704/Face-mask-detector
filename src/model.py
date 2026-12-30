
import tensorflow as tf


# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

IMAGE_SIZE = (224, 224)
NUM_CLASSES = 3

LEARNING_RATE = 0.001
DROPOUT_RATE = 0.3

CLASS_NAMES = [
    "with_mask",
    "improper_mask",
    "without_mask",
]


# --------------------------------------------------
# BUILD MODEL
# --------------------------------------------------

def build_model(
    num_classes=NUM_CLASSES,
    train_base=False
):

    # Data augmentation
    data_augmentation = tf.keras.Sequential(
        [
            tf.keras.layers.RandomFlip(
                "horizontal"
            ),

            tf.keras.layers.RandomRotation(
                0.08
            ),

            tf.keras.layers.RandomZoom(
                0.10
            ),

            tf.keras.layers.RandomContrast(
                0.10
            ),
        ],
        name="data_augmentation"
    )

    # Pretrained MobileNetV2 backbone
    base_model = tf.keras.applications.MobileNetV2(
        input_shape=(*IMAGE_SIZE, 3),
        include_top=False,
        weights="imagenet"
    )

    # Freeze pretrained layers initially
    base_model.trainable = train_base

    inputs = tf.keras.Input(
        shape=(*IMAGE_SIZE, 3),
        name="input_image"
    )

    # Augmentation only runs during training
    x = data_augmentation(inputs)

    # MobileNetV2 preprocessing
    x = tf.keras.layers.Rescaling(
        scale=1.0 / 127.5,
        offset=-1
    )(x)

    # Feature extraction
    x = base_model(
        x,
        training=False
    )

    # Classification head
    x = tf.keras.layers.GlobalAveragePooling2D()(x)

    x = tf.keras.layers.Dropout(
        DROPOUT_RATE
    )(x)

    outputs = tf.keras.layers.Dense(
        num_classes,
        activation="softmax",
        name="mask_predictions"
    )(x)

    model = tf.keras.Model(
        inputs=inputs,
        outputs=outputs,
        name="FaceMaskClassifier"
    )

    return model, base_model


# --------------------------------------------------
# COMPILE MODEL
# --------------------------------------------------

def compile_model(model, learning_rate=LEARNING_RATE):

    model.compile(
        optimizer=tf.keras.optimizers.Adam(
            learning_rate=learning_rate
        ),

        loss="sparse_categorical_crossentropy",

        metrics=[
            "accuracy"
        ]
    )

    return model


# --------------------------------------------------
# TEST MODEL
# --------------------------------------------------

if __name__ == "__main__":

    model, base_model = build_model()

    model = compile_model(model)

    print("\n========== MODEL SUMMARY ==========")

    model.summary()

    print("\nTotal parameters:", model.count_params())

    print(
        "\nTrainable parameters:",
        sum(
            tf.size(variable).numpy()
            for variable in model.trainable_variables
        )
    )

    print("\nModel created successfully!")
