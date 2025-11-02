# Eye State Detection - Real-Time Drowsiness Alert System

A real-time eye state detection application that uses a trained CNN model to monitor whether your eyes are open or closed, with an alarm system to alert you if you show signs of drowsiness.

## Features

- **Real-time Detection**: Uses webcam to continuously monitor eye state
- **High Accuracy**: Leverages a pre-trained CNN model with 98-99% accuracy
- **Face Mesh Integration**: Uses Mediapipe Face Mesh for precise eye landmark detection
- **Drowsiness Alert**: Triggers an alarm if both eyes remain closed for more than 2 seconds
- **Visual Feedback**: Displays bounding boxes and labels around detected eyes
- **Smooth Predictions**: Uses rolling average to stabilize detection results

## Requirements

- Python 3.8 or higher
- Webcam (laptop or external)
- Trained model file: `eye_state_model.h5`

## Installation

1. Install the required dependencies:

```powershell
pip install -r requirements.txt
```

Or install individually:

```powershell
pip install opencv-python mediapipe tensorflow numpy pygame
```

2. Ensure `eye_state_model.h5` is in the same directory as the script.

## Usage

Run the script:

```powershell
python eye_state_detector.py
```

**Controls:**
- Press `q` to quit the application

## How It Works

1. **Webcam Capture**: Opens your default webcam feed, make sure there is good lighting.
2. **Face Detection**: Uses Mediapipe Face Mesh to detect facial landmarks
3. **Eye Extraction**: Extracts left and right eye regions with padding
4. **Preprocessing**: 
   - Converts eye region to grayscale
   - Resizes to 64×64 pixels
   - Normalizes pixel values to [0, 1]
   - Reshapes to (1, 64, 64, 1) for CNN input
5. **Prediction**: 
   - Model outputs probability (0-1)
   - > 0.5 = "Open"
   - ≤ 0.5 = "Closed"
6. **Drowsiness Detection**:
   - Tracks how long both eyes remain closed
   - If closed for > 2 seconds → alarm plays
   - Opens eyes → alarm stops

## Visual Indicators

- **Green Box**: Eye is open
- **Red Box**: Eye is closed
- **Yellow Text**: Warning with timer when eyes are closing
- **Red Alert**: "DROWSINESS ALERT!" when alarm triggers

## Model Information

The CNN model (`eye_state_model.h5`) was trained on:
- **Input**: Grayscale 64×64 images of eyes
- **Classes**: Open (1.0) and Closed (0.0)
- **Accuracy**: ~98-99%
- **Normalization**: Input images normalized to [0, 1]

## Troubleshooting

**Issue**: Webcam not opening
- **Solution**: Check if another application is using the webcam, or try changing `cv2.VideoCapture(0)` to `cv2.VideoCapture(1)`

**Issue**: No alarm sound
- **Solution**: Install pygame (`pip install pygame`) or use system beep (terminal alert)

**Issue**: Model file not found
- **Solution**: Ensure `eye_state_model.h5` is in the same directory as the script

**Issue**: Poor detection accuracy
- **Solution**: Ensure good lighting conditions and that your face is clearly visible to the webcam

## Customization

You can modify these parameters in the code:

- **Alarm threshold**: Change `self.ALARM_THRESHOLD = 2.0` (seconds)
- **Smoothing buffer**: Change `maxlen=3` in deque initialization
- **Eye padding**: Change `padding=10` in `get_eye_region()`
- **Detection confidence**: Adjust `min_detection_confidence` and `min_tracking_confidence` in Face Mesh initialization

## Dependencies Explained

- **opencv-python**: Webcam capture and image processing
- **mediapipe**: Face mesh detection for eye landmarks
- **tensorflow**: Loading and running the CNN model
- **numpy**: Numerical operations and array handling
- **pygame**: Audio playback for alarm system

## License

This is a demonstration project for educational purposes.
