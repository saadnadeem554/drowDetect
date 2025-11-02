"""
Real-Time Eye State Detection System
Uses a trained CNN model to detect open/closed eyes and alert when drowsiness is detected.
"""

import cv2
import numpy as np
import mediapipe as mp
import tensorflow as tf
from tensorflow.keras.models import load_model
import time
import threading
from collections import deque

# Try to import pygame for better audio control, fallback to playsound
try:
    import pygame
    pygame.mixer.init()
    USE_PYGAME = True
except ImportError:
    try:
        from playsound import playsound
        USE_PYGAME = False
    except ImportError:
        print("Warning: Neither pygame nor playsound available. Alarm will not sound.")
        USE_PYGAME = None


class EyeStateDetector:
    """Main class for eye state detection and drowsiness alert system."""
    
    def __init__(self, model_path='eye_state_model.h5'):
        """
        Initialize the eye state detector.
        
        Args:
            model_path (str): Path to the trained CNN model file
        """
        # Load the trained CNN model
        print("Loading eye state model...")
        self.model = load_model(model_path)
        print("Model loaded successfully!")
        
        # Initialize Mediapipe Face Mesh
        self.mp_face_mesh = mp.solutions.face_mesh
        self.face_mesh = self.mp_face_mesh.FaceMesh(
            max_num_faces=1,
            refine_landmarks=True,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5
        )
        
        # Mediapipe drawing utilities
        self.mp_drawing = mp.solutions.drawing_utils
        
        # Eye landmark indices for Mediapipe Face Mesh
        # Left eye indices
        self.LEFT_EYE = [362, 382, 381, 380, 374, 373, 390, 249, 263, 466, 388, 387, 386, 385, 384, 398]
        # Right eye indices
        self.RIGHT_EYE = [33, 7, 163, 144, 145, 153, 154, 155, 133, 173, 157, 158, 159, 160, 161, 246]
        
        # Tracking variables
        self.closed_eyes_start_time = None
        self.alarm_playing = False
        self.alarm_thread = None
        
        # Smoothing buffer for predictions (increased for better stability)
        self.left_eye_buffer = deque(maxlen=5)
        self.right_eye_buffer = deque(maxlen=5)
        
        # Alarm threshold (seconds)
        self.ALARM_THRESHOLD = 2.0
        
    def get_eye_region(self, frame, landmarks, eye_indices, padding=15):
        """
        Extract eye region from frame using landmarks.
        
        Args:
            frame: Input frame
            landmarks: Face mesh landmarks
            eye_indices: List of landmark indices for the eye
            padding: Additional pixels around the eye region
            
        Returns:
            Cropped and processed eye image, bounding box coordinates, visibility flag
        """
        h, w, _ = frame.shape
        
        # Get all eye landmark coordinates
        eye_points = []
        
        for idx in eye_indices:
            landmark = landmarks[idx]
            x = int(landmark.x * w)
            y = int(landmark.y * h)
            eye_points.append((x, y))
        
        # Calculate bounding box
        x_coords = [p[0] for p in eye_points]
        y_coords = [p[1] for p in eye_points]
        
        x_min = max(0, min(x_coords) - padding)
        x_max = min(w, max(x_coords) + padding)
        y_min = max(0, min(y_coords) - padding)
        y_max = min(h, max(y_coords) + padding)
        
        # Check if bounding box is reasonable (not too small or collapsed)
        box_width = x_max - x_min
        box_height = y_max - y_min
        
        # If bounding box is too small, eye is probably not visible
        if box_width < 20 or box_height < 15:
            return None, (x_min, y_min, x_max, y_max), False
        
        # Crop eye region
        eye_region = frame[y_min:y_max, x_min:x_max]
        
        # Handle edge cases where crop is too small or invalid
        if eye_region.size == 0 or eye_region.shape[0] < 10 or eye_region.shape[1] < 10:
            return None, (x_min, y_min, x_max, y_max), False
        
        # Check if the eye region has enough variance (not just a flat color)
        # This helps detect if the region is actually visible
        gray_region = cv2.cvtColor(eye_region, cv2.COLOR_BGR2GRAY)
        variance = np.var(gray_region)
        
        # If variance is too low, it might be occluded or not visible
        if variance < 50:  # Very low variance means likely not a real eye
            return None, (x_min, y_min, x_max, y_max), False
        
        return eye_region, (x_min, y_min, x_max, y_max), True
    
    def preprocess_eye(self, eye_region):
        """
        Preprocess eye region for model prediction.
        
        Args:
            eye_region: Cropped eye image
            
        Returns:
            Preprocessed image ready for CNN input
        """
        # Convert to grayscale
        gray_eye = cv2.cvtColor(eye_region, cv2.COLOR_BGR2GRAY)
        
        # Resize to 64x64 (model input size)
        resized_eye = cv2.resize(gray_eye, (64, 64))
        
        # Normalize to [0, 1]
        normalized_eye = resized_eye / 255.0
        
        # Reshape for model input: (1, 64, 64, 1)
        preprocessed = normalized_eye.reshape(1, 64, 64, 1)
        
        return preprocessed
    
    def predict_eye_state(self, eye_region, buffer, is_visible):
        """
        Predict whether eye is open or closed.
        
        Args:
            eye_region: Cropped eye image
            buffer: Smoothing buffer for predictions
            is_visible: Whether the eye region is visible
            
        Returns:
            Tuple of (prediction_value, state_label)
        """
        if eye_region is None or not is_visible:
            # Clear buffer when eye is not visible
            buffer.clear()
            return None, "Not Visible"
        
        # Preprocess the eye image
        preprocessed = self.preprocess_eye(eye_region)
        
        # Get model prediction
        prediction = self.model.predict(preprocessed, verbose=0)[0][0]
        
        # Add to buffer for smoothing
        buffer.append(prediction)
        
        # Use average of buffer for more stable predictions
        avg_prediction = np.mean(buffer)
        
        # Adjusted threshold for better closed eye detection
        # Threshold of 0.45 is slightly more sensitive to closed eyes
        state = "Open" if avg_prediction > 0.45 else "Closed"
        
        return avg_prediction, state
    
    def play_alarm(self):
        """Play alarm sound in a separate thread."""
        if USE_PYGAME is None:
            return
        
        if USE_PYGAME:
            # Generate a simple beep using pygame
            try:
                # Create a simple square wave beep
                sample_rate = 22050
                duration = 0.5  # seconds
                frequency = 440  # Hz (A note)
                
                # Generate samples
                n_samples = int(round(duration * sample_rate))
                buf = np.sin(2 * np.pi * np.arange(n_samples) * frequency / sample_rate)
                buf = (buf * 32767).astype(np.int16)
                
                # Convert to stereo
                stereo_buf = np.column_stack((buf, buf))
                
                # Play sound
                sound = pygame.sndarray.make_sound(stereo_buf)
                while self.alarm_playing:
                    sound.play()
                    time.sleep(0.6)
            except Exception as e:
                print(f"Alarm error: {e}")
        else:
            # Use playsound (provide your own alarm.wav file if available)
            # For demo, we'll just print
            while self.alarm_playing:
                print("\a")  # Terminal beep
                time.sleep(0.5)
    
    def start_alarm(self):
        """Start the alarm in a separate thread."""
        if not self.alarm_playing:
            self.alarm_playing = True
            self.alarm_thread = threading.Thread(target=self.play_alarm, daemon=True)
            self.alarm_thread.start()
    
    def stop_alarm(self):
        """Stop the alarm."""
        self.alarm_playing = False
    
    def run(self):
        """Main loop for real-time eye state detection."""
        # Initialize webcam
        cap = cv2.VideoCapture(0)
        
        if not cap.isOpened():
            print("Error: Could not open webcam.")
            return
        
        print("Starting eye state detection...")
        print("Press 'q' to quit.")
        
        while True:
            ret, frame = cap.read()
            if not ret:
                print("Failed to grab frame.")
                break
            
            # Flip frame horizontally for mirror effect
            frame = cv2.flip(frame, 1)
            
            # Convert BGR to RGB for Mediapipe
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            
            # Process frame with Face Mesh
            results = self.face_mesh.process(rgb_frame)
            
            left_state = None
            right_state = None
            
            if results.multi_face_landmarks:
                for face_landmarks in results.multi_face_landmarks:
                    landmarks = face_landmarks.landmark
                    
                    # Process left eye
                    left_eye_region, left_bbox, left_visible = self.get_eye_region(
                        frame, landmarks, self.LEFT_EYE
                    )
                    left_pred, left_state = self.predict_eye_state(
                        left_eye_region, self.left_eye_buffer, left_visible
                    )
                    
                    # Process right eye
                    right_eye_region, right_bbox, right_visible = self.get_eye_region(
                        frame, landmarks, self.RIGHT_EYE
                    )
                    right_pred, right_state = self.predict_eye_state(
                        right_eye_region, self.right_eye_buffer, right_visible
                    )
                    
                    # Draw bounding boxes and labels for left eye
                    if left_state:
                        x_min, y_min, x_max, y_max = left_bbox
                        # Color coding: Green=Open, Red=Closed, Gray=Not Visible
                        if left_state == "Not Visible":
                            color = (128, 128, 128)
                        elif left_state == "Open":
                            color = (0, 255, 0)
                        else:
                            color = (0, 0, 255)
                        
                        cv2.rectangle(frame, (x_min, y_min), (x_max, y_max), color, 2)
                        label = f"L: {left_state}"
                        if left_pred is not None:
                            label += f" ({left_pred:.2f})"
                        cv2.putText(
                            frame, label, (x_min, y_min - 10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2
                        )
                    
                    # Draw bounding boxes and labels for right eye
                    if right_state:
                        x_min, y_min, x_max, y_max = right_bbox
                        # Color coding: Green=Open, Red=Closed, Gray=Not Visible
                        if right_state == "Not Visible":
                            color = (128, 128, 128)
                        elif right_state == "Open":
                            color = (0, 255, 0)
                        else:
                            color = (0, 0, 255)
                        
                        cv2.rectangle(frame, (x_min, y_min), (x_max, y_max), color, 2)
                        label = f"R: {right_state}"
                        if right_pred is not None:
                            label += f" ({right_pred:.2f})"
                        cv2.putText(
                            frame, label, (x_min, y_min - 10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2
                        )
            
            # Check if both eyes are closed (only trigger if eyes are visible)
            both_closed = (
                left_state == "Closed" and 
                right_state == "Closed" and
                left_state != "Not Visible" and
                right_state != "Not Visible"
            )
            
            # Reset if either eye is not visible
            if left_state == "Not Visible" or right_state == "Not Visible":
                self.closed_eyes_start_time = None
                self.stop_alarm()
            
            if both_closed:
                if self.closed_eyes_start_time is None:
                    self.closed_eyes_start_time = time.time()
                else:
                    elapsed = time.time() - self.closed_eyes_start_time
                    
                    # Display warning
                    if elapsed < self.ALARM_THRESHOLD:
                        warning_text = f"Eyes closed: {elapsed:.1f}s"
                        cv2.putText(
                            frame, warning_text, (10, 30),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2
                        )
                    else:
                        # Trigger alarm
                        cv2.putText(
                            frame, "DROWSINESS ALERT!", (10, 30),
                            cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 3
                        )
                        self.start_alarm()
            else:
                # Reset timer and stop alarm when eyes open
                self.closed_eyes_start_time = None
                self.stop_alarm()
            
            # Display status
            status_text = f"Left: {left_state or 'N/A'} | Right: {right_state or 'N/A'}"
            cv2.putText(
                frame, status_text, (10, frame.shape[0] - 10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2
            )
            
            # Show frame
            cv2.imshow('Eye State Detection', frame)
            
            # Exit on 'q' key
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
        
        # Cleanup
        self.stop_alarm()
        cap.release()
        cv2.destroyAllWindows()
        self.face_mesh.close()
        print("Detection stopped.")


def main():
    """Main entry point."""
    try:
        detector = EyeStateDetector(model_path='eye_state_model.h5')
        detector.run()
    except FileNotFoundError:
        print("Error: Could not find 'eye_state_model.h5'. Please ensure the model file is in the current directory.")
    except Exception as e:
        print(f"An error occurred: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()
