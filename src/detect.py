"""Run face detection + gender classification on one or more images.

Detects faces with cvlib, crops each face, classifies it with a Keras
gender-classification model, and draws the predicted label and confidence
back onto the image.

Examples:
    # Use the pretrained model (downloaded automatically) on a single image
    python -m src.detect --image photos/1.jpg --output out/1.jpg

    # Use your own trained model on every image in a folder
    python -m src.detect --input-dir photos/ --output-dir out/ --model gender_cnn.h5
"""

import argparse
import glob
import os

import cv2
import cvlib as cv
import numpy as np
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.image import img_to_array
from tensorflow.keras.utils import get_file

CLASSES = ["man", "woman"]
FACE_SIZE = (96, 96)

PRETRAINED_MODEL_URL = (
    "https://github.com/GilLevi/AgeGenderDeepLearning/raw/master/models/gender_net.caffemodel"
)


def get_pretrained_model_path():
    """Download (and cache) the pretrained gender detection model, returning its local path."""
    return get_file(
        "gender_detection.model",
        PRETRAINED_MODEL_URL,
        cache_subdir="pre-trained",
        cache_dir=os.getcwd(),
    )


def detect_and_label_faces(image, model, classes=CLASSES):
    """Detect faces in `image`, classify each one, and draw labeled boxes.

    Args:
        image: a BGR image as loaded by cv2.imread.
        model: a loaded Keras model that outputs per-class probabilities.
        classes: ordered list of class names matching the model's output.

    Returns:
        The same image, annotated in place, and a list of (label, confidence) tuples.
    """
    faces, _confidences = cv.detect_face(image)
    results = []

    for face_box in faces:
        start_x, start_y, end_x, end_y = face_box

        face_crop = np.copy(image[start_y:end_y, start_x:end_x])
        if face_crop.size == 0:
            continue

        face_crop = cv2.resize(face_crop, FACE_SIZE)
        face_crop = face_crop.astype("float") / 255.0
        face_crop = img_to_array(face_crop)
        face_crop = np.expand_dims(face_crop, axis=0)

        predictions = model.predict(face_crop, verbose=0)[0]
        class_idx = int(np.argmax(predictions))
        label = classes[class_idx]
        confidence = float(predictions[class_idx])
        results.append((label, confidence))

        cv2.rectangle(image, (start_x, start_y), (end_x, end_y), (0, 255, 0), 2)
        text_y = start_y - 10 if start_y - 10 > 10 else start_y + 10
        cv2.putText(
            image,
            f"{label}: {confidence * 100:.2f}%",
            (start_x, text_y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 255, 0),
            2,
        )

    return image, results


def process_image(image_path, model, output_path=None):
    image = cv2.imread(image_path)
    if image is None:
        raise FileNotFoundError(f"Could not read image: {image_path}")

    annotated, results = detect_and_label_faces(image, model)

    if output_path:
        os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
        cv2.imwrite(output_path, annotated)

    return results


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--image", help="Path to a single input image")
    source.add_argument("--input-dir", help="Path to a folder of input images (*.jpg, *.png)")

    parser.add_argument("--output", help="Where to save the annotated image (used with --image)")
    parser.add_argument("--output-dir", help="Where to save annotated images (used with --input-dir)")
    parser.add_argument(
        "--model",
        help="Path to a trained .h5 Keras model. If omitted, the pretrained model is downloaded.",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    model_path = args.model or get_pretrained_model_path()
    model = load_model(model_path)

    if args.image:
        output_path = args.output or "gender_detection_output.jpg"
        results = process_image(args.image, model, output_path)
        print(f"{args.image}: {results} -> saved to {output_path}")
    else:
        output_dir = args.output_dir or "output"
        image_paths = sorted(
            glob.glob(os.path.join(args.input_dir, "*.jpg"))
            + glob.glob(os.path.join(args.input_dir, "*.png"))
        )
        if not image_paths:
            print(f"No .jpg/.png images found in {args.input_dir}")
            return

        for image_path in image_paths:
            output_path = os.path.join(output_dir, os.path.basename(image_path))
            results = process_image(image_path, model, output_path)
            print(f"{image_path}: {results} -> saved to {output_path}")


if __name__ == "__main__":
    main()
