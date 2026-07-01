"""CNN architecture for the gender classification model.

Small VGG-style convolutional network: three conv blocks (32 / 64 / 128
filters) each followed by batch normalization and max-pooling, then a
dense classification head. Input images are 96x96 RGB.
"""

from tensorflow.keras import layers, models


def build_model(input_shape=(96, 96, 3), num_classes=2):
    """Build and return the (uncompiled) gender-classification CNN.

    Args:
        input_shape: shape of the input images, (height, width, channels).
        num_classes: number of output classes (2 for man/woman).

    Returns:
        A `tf.keras.Model` instance.
    """
    model = models.Sequential(name="gender_cnn")

    # Block 1
    model.add(layers.Conv2D(32, (3, 3), padding="same", input_shape=input_shape))
    model.add(layers.Activation("relu"))
    model.add(layers.BatchNormalization())
    model.add(layers.MaxPooling2D(pool_size=(3, 3)))
    model.add(layers.Dropout(0.25))

    # Block 2
    model.add(layers.Conv2D(64, (3, 3), padding="same"))
    model.add(layers.Activation("relu"))
    model.add(layers.BatchNormalization())
    model.add(layers.Conv2D(64, (3, 3), padding="same"))
    model.add(layers.Activation("relu"))
    model.add(layers.BatchNormalization())
    model.add(layers.MaxPooling2D(pool_size=(2, 2)))
    model.add(layers.Dropout(0.25))

    # Block 3
    model.add(layers.Conv2D(128, (3, 3), padding="same"))
    model.add(layers.Activation("relu"))
    model.add(layers.BatchNormalization())
    model.add(layers.Conv2D(128, (3, 3), padding="same"))
    model.add(layers.Activation("relu"))
    model.add(layers.BatchNormalization())
    model.add(layers.MaxPooling2D(pool_size=(2, 2)))
    model.add(layers.Dropout(0.25))

    # Classification head
    model.add(layers.Flatten())
    model.add(layers.Dense(1024))
    model.add(layers.Activation("relu"))
    model.add(layers.BatchNormalization())
    model.add(layers.Dropout(0.5))
    model.add(layers.Dense(num_classes, activation="softmax"))

    return model
