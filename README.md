# Facial Emotion Recognition System

This project implements a facial emotion recognition system using deep learning. It can detect and classify emotions from facial images.

## Setup

1. Install the required dependencies:
   ```bash
   pip install -r requirements.txt
   ```

2. Download the required model files by running:
   ```bash
   python download_models.py
   ```
   Then manually download the following files and place them in the project directory:
   - `facial_expression_model_structure.json`
   - `facial_expression_model_weights.h5`

## Usage

Run the emotion detection script:
```bash
python emotion_detection.py
```

When prompted, enter the path to an image file containing a face. The script will:
1. Detect faces in the image
2. Classify the emotion for each face
3. Display the result with bounding boxes and emotion labels

## Folder Structure
- `Angry/` - Contains images of angry faces
- `Fear/` - Contains images of fearful faces
- `Happy/` - Contains images of happy faces
- `Sad/` - Contains images of sad faces
- `Surprise/` - Contains images of surprised faces

## Requirements
- Python 3.6+
- OpenCV
- TensorFlow/Keras
- NumPy

## Note
For best results, use clear frontal face images with good lighting conditions.
