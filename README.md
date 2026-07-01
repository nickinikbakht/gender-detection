# Gender Detection

A small computer-vision project that classifies the perceived gender of
faces in an image. It has two parts:

1. **A custom CNN** (`src/model.py`, `src/train.py`) trained from scratch
   on a labeled `man` / `woman` image dataset.
2. **A face-detection + classification pipeline** (`src/detect.py`) that
   uses [cvlib](https://github.com/arunponnusamy/cvlib) to find faces in an
   image, then classifies each face — either with the custom-trained model
   above, or with a pretrained gender-classification model downloaded
   automatically on first run.

This started as a coursework notebook (see `notebooks/`) and has been
cleaned up here into a runnable, version-control-friendly project.

## Project structure

```
gender-detection/
├── src/
│   ├── model.py     # CNN architecture
│   ├── train.py     # Training script (CLI)
│   └── detect.py     # Face detection + gender classification (CLI)
├── notebooks/
│   └── GenderDetection.ipynb   # Original exploratory notebook, cleaned up
├── requirements.txt
└── README.md
```

## Setup

```bash
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Training your own model

Organize your dataset as class-named subfolders:

```
data/
├── Training/
│   ├── man/
│   └── woman/
└── Validation/
    ├── man/
    └── woman/
```

Then run:

```bash
python -m src.train --train-dir data/Training --valid-dir data/Validation --epochs 25
```

This saves the trained model to `gender_cnn.h5` and a loss/accuracy plot to
`training_history.png` (paths are configurable — see `--help`).

## Running detection on images

With the pretrained model (downloaded automatically):

```bash
python -m src.detect --image photos/sample.jpg --output out/sample.jpg
```

With your own trained model, on a whole folder of images:

```bash
python -m src.detect --input-dir photos/ --output-dir out/ --model gender_cnn.h5
```

## Model architecture

The custom CNN is a small VGG-style network:

- 3 convolutional blocks (32 → 64 → 128 filters), each with batch
  normalization and max-pooling
- A dense head (1024 units) with dropout
- A softmax output over `man` / `woman`

## Notes and known limitations

- The dataset used originally isn't included in this repo; you'll need to
  supply your own labeled images to train from scratch.
- `cvlib`'s face detector and the pretrained Caffe-based gender model are
  both older, unmaintained components — accuracy on the pretrained path may
  be uneven on images that differ a lot from its training data.
- Predicting gender from appearance is inherently a coarse, imperfect
  proxy, and this project is a learning exercise rather than a
  production-grade or ethically vetted classifier.

## Original coursework notebook

`notebooks/GenderDetection.ipynb` keeps the original experiment (training
run details, results discussion, and a written commentary on what did and
didn't work) in a cleaned-up form — outputs and duplicate cells trimmed,
Colab-only cells clearly marked, but the content otherwise unchanged.
