"""Train the gender-classification CNN on a labeled image folder dataset.

Expects the data to be laid out as:

    <train_dir>/man/*.jpg
    <train_dir>/woman/*.jpg
    <valid_dir>/man/*.jpg
    <valid_dir>/woman/*.jpg

Example:
    python -m src.train --train-dir data/Training --valid-dir data/Validation
"""

import argparse
import os

import matplotlib

matplotlib.use("Agg")  # allow running on machines without a display
import matplotlib.pyplot as plt
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.preprocessing.image import ImageDataGenerator

from src.model import build_model

IMG_SIZE = (96, 96)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-dir", required=True, help="Path to training image folders")
    parser.add_argument("--valid-dir", required=True, help="Path to validation image folders")
    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--output-model", default="gender_cnn.h5", help="Where to save the trained model")
    parser.add_argument("--plot-path", default="training_history.png", help="Where to save the loss/accuracy plot")
    return parser.parse_args()


def build_data_generators(train_dir, valid_dir, batch_size):
    train_datagen = ImageDataGenerator(
        rotation_range=20,
        zoom_range=0.15,
        width_shift_range=0.2,
        height_shift_range=0.2,
        shear_range=0.15,
        horizontal_flip=True,
        rescale=1 / 255,
    )
    # No augmentation for validation, just rescaling.
    valid_datagen = ImageDataGenerator(rescale=1 / 255)

    train_generator = train_datagen.flow_from_directory(
        train_dir, batch_size=batch_size, target_size=IMG_SIZE, class_mode="categorical"
    )
    valid_generator = valid_datagen.flow_from_directory(
        valid_dir, batch_size=batch_size, target_size=IMG_SIZE, class_mode="categorical"
    )
    return train_generator, valid_generator


def plot_history(history, output_path):
    plt.style.use("ggplot")
    plt.figure(figsize=(10, 10))
    epochs_range = range(len(history.history["loss"]))
    plt.plot(epochs_range, history.history["loss"], label="train_loss")
    plt.plot(epochs_range, history.history["val_loss"], label="val_loss")
    plt.plot(epochs_range, history.history["accuracy"], label="train_accuracy")
    plt.plot(epochs_range, history.history["val_accuracy"], label="val_accuracy")
    plt.title("Training Loss and Accuracy")
    plt.xlabel("Epoch")
    plt.ylabel("Loss / Accuracy")
    plt.legend(loc="upper right")
    plt.savefig(output_path)


def main():
    args = parse_args()

    train_generator, valid_generator = build_data_generators(args.train_dir, args.valid_dir, args.batch_size)

    model = build_model(input_shape=IMG_SIZE + (3,), num_classes=train_generator.num_classes)
    optimizer = Adam(learning_rate=args.learning_rate, decay=args.learning_rate / args.epochs)
    model.compile(loss="categorical_crossentropy", optimizer=optimizer, metrics=["accuracy"])
    model.summary()

    steps_per_epoch = train_generator.n // train_generator.batch_size
    validation_steps = valid_generator.n // valid_generator.batch_size

    history = model.fit(
        train_generator,
        steps_per_epoch=steps_per_epoch,
        validation_data=valid_generator,
        validation_steps=validation_steps,
        epochs=args.epochs,
    )

    model.save(args.output_model)
    print(f"Saved trained model to {os.path.abspath(args.output_model)}")

    plot_history(history, args.plot_path)
    print(f"Saved training curves to {os.path.abspath(args.plot_path)}")


if __name__ == "__main__":
    main()
