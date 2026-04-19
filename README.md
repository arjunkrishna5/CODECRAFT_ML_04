# Hand Gesture Recognition

A deep learning project that classifies 10 different hand gestures using a Convolutional Neural Network (CNN). The project includes a PyTorch model initially trained on the [LeapGestRecog](https://www.kaggle.com/datasets/gti-upm/leapgestrecog) dataset and a web interface built with Gradio for real-time inference using uploaded images or a webcam.

## Features
- **CNN Model**: Custom PyTorch architecture (`model.py`) optimized for Grayscale hand gesture images.
- **Interactive Web Interface**: Gradio-powered web app (`app.py`) allowing for instant testing via webcam or image upload.
- **Gesture Variations**: Recognizes 10 classes including Palm, Fist, Thumb, Index, OK, etc.

## Installation

1. Clone this repository:
   ```bash
   git clone <your-github-repo-url>
   cd <your-repo-folder>
   ```

2. Install the necessary Python packages:
   ```bash
   pip install -r requirements.txt
   ```

3. **Note on Model Weights:** Due to GitHub's file size limits, the trained model (`best_model.pth`) is excluded from this repository. You can either:
   - Run `train.py` (after downloading the LeapGestRecog dataset) to train the model from scratch.
   - Look for the model release if the author uploaded it elsewhere.

## Usage

To start the interactive web application just run:
```bash
python app.py
```
This will start a local web server (usually at `http://127.0.0.1:7860/`) where you can try out the gesture recognition!

## Training & Evaluation
If you wish to train the model yourself or run evaluations:
1. Extract the LeapGestRecog dataset into a folder.
2. Train the model:
   ```bash
   python train.py --data_dir "path/to/LeapGestRecog" --epochs 10
   ```
3. Evaluate the model:
   ```bash
   python evaluate.py --data_dir "path/to/LeapGestRecog"
   ```
