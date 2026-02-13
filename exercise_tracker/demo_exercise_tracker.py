"""
Demo script for real-time exercise tracking using the trained model
This script uses your webcam to detect and count exercises like push-ups
"""
import cv2
import numpy as np
import time
import os
import tensorflow as tf
from models.exercise_classifier import ExerciseClassifier
from utils.data_processor import DataProcessor
import mediapipe as mp

class RealTimeExerciseTracker:
    def __init__(self, model_path="exercise_tracking_model.h5"):
        self.model_path = model_path
        self.processor = DataProcessor()
        self.exercise_classifier = None
        self.rep_counts = {'push-up': 0, 'sit-up': 0, 'squat': 0, 'jumping-jack': 0}
        self.current_exercise = None
        self.exercise_start_time = None
        self.previous_exercise = None
        self.rep_timing = []  # Store timing of repetitions
        
        # Initialize MediaPipe Pose for pose estimation
        mp_pose = mp.solutions.pose
        self.pose = mp_pose.Pose(
            static_image_mode=False,
            model_complexity=1,
            enable_segmentation=False,
            min_detection_confidence=0.5
        )
        
        # Exercise phase tracking (for counting reps)
        self.exercise_phase = None  # 'up', 'down', or None
        self.phase_transition_count = 0
        self.last_phase_change_time = time.time()
        
        # Load the trained model
        self.load_trained_model()
        
        # Exercise-specific thresholds for rep counting
        self.exercise_thresholds = {
            'push-up': {'min_change_time': 0.5, 'angle_threshold': 20},
            'sit-up': {'min_change_time': 0.8, 'angle_threshold': 15},
            'squat': {'min_change_time': 0.6, 'angle_threshold': 25},
            'jumping-jack': {'min_change_time': 0.3, 'angle_threshold': 10}
        }
    
    def load_trained_model(self):
        """Load the pre-trained exercise classification model."""
        if os.path.exists(self.model_path):
            print(f"Loading model from {self.model_path}")
            try:
                # Load the trained model
                self.exercise_classifier = ExerciseClassifier()
                self.exercise_classifier.model = tf.keras.models.load_model(self.model_path)
                print("Model loaded successfully!")
            except Exception as e:
                print(f"Error loading model: {e}")
                print("Using a randomly initialized model for demo purposes")
                self.exercise_classifier = ExerciseClassifier()
        else:
            print(f"Model file {self.model_path} not found. Using a randomly initialized model for demo.")
            self.exercise_classifier = ExerciseClassifier()
    
    def calculate_angle(self, landmark1, landmark2, landmark3):
        """Calculate angle between three landmarks (in degrees)."""
        # Get coordinates
        x1, y1 = landmark1.x, landmark1.y
        x2, y2 = landmark2.x, landmark2.y  
        x3, y3 = landmark3.x, landmark3.y
        
        # Calculate the angle
        angle = np.arctan2(y3-y2, x3-x2) - np.arctan2(y1-y2, x1-x2)
        angle = np.abs(angle * 180.0 / np.pi)
        
        if angle > 180:
            angle = 360 - angle
            
        return angle
    
    def detect_exercise_phase(self, landmarks, exercise_type):
        """Detect the phase of the exercise to count repetitions."""
        if not landmarks:
            return False, 0
        
        # Different phase detection for different exercises
        if exercise_type == 'push-up':
            # For push-ups, use arm angle
            try:
                # Left shoulder, elbow, wrist
                left_shoulder = landmarks[mp.solutions.pose.PoseLandmark.LEFT_SHOULDER.value]
                left_elbow = landmarks[mp.solutions.pose.PoseLandmark.LEFT_ELBOW.value]
                left_wrist = landmarks[mp.solutions.pose.PoseLandmark.LEFT_WRIST.value]
                
                # Calculate arm angle
                arm_angle = self.calculate_angle(left_shoulder, left_elbow, left_wrist)
                
                # Determine phase based on arm angle
                current_phase = 'up' if arm_angle > 140 else 'down'
                
                # Check for phase transition
                if (self.exercise_phase != current_phase and 
                    time.time() - self.last_phase_change_time > self.exercise_thresholds['push-up']['min_change_time']):
                    
                    self.exercise_phase = current_phase
                    self.last_phase_change_time = time.time()
                    
                    # Count rep when transitioning from down to up
                    if current_phase == 'up' and self.exercise_phase == 'down':
                        self.rep_counts['push-up'] += 1
                        self.rep_timing.append(time.time())
                        return True, self.rep_counts['push-up']
                        
            except (IndexError, AttributeError):
                pass
                
        elif exercise_type == 'squat':
            # For squats, use hip-knee-ankle angle
            try:
                # Left hip, knee, ankle
                left_hip = landmarks[mp.solutions.pose.PoseLandmark.LEFT_HIP.value]
                left_knee = landmarks[mp.solutions.pose.PoseLandmark.LEFT_KNEE.value]
                left_ankle = landmarks[mp.solutions.pose.PoseLandmark.LEFT_ANKLE.value]
                
                # Calculate leg angle
                leg_angle = self.calculate_angle(left_hip, left_knee, left_ankle)
                
                # Determine phase based on leg angle
                current_phase = 'up' if leg_angle > 160 else 'down'
                
                # Check for phase transition
                if (self.exercise_phase != current_phase and 
                    time.time() - self.last_phase_change_time > self.exercise_thresholds['squat']['min_change_time']):
                    
                    self.exercise_phase = current_phase
                    self.last_phase_change_time = time.time()
                    
                    # Count rep when transitioning from down to up
                    if current_phase == 'up' and self.exercise_phase == 'down':
                        self.rep_counts['squat'] += 1
                        self.rep_timing.append(time.time())
                        return True, self.rep_counts['squat']
                        
            except (IndexError, AttributeError):
                pass
        
        return False, 0
    
    def preprocess_frame_for_prediction(self, image):
        """Preprocess a frame for model prediction."""
        # Extract pose features using the DataProcessor
        features = self.processor.extract_pose_features(image)
        
        if features is None:
            return None
            
        # Get the expected input shape from the model
        expected_shape = self.exercise_classifier.model.input_shape[1] if hasattr(self.exercise_classifier.model, 'input_shape') and len(self.exercise_classifier.model.input_shape) > 1 else len(features)
        
        # Handle shape mismatch by padding or truncating
        if len(features) < expected_shape:
            # Pad with zeros
            padded_features = np.zeros(expected_shape)
            padded_features[:len(features)] = features
            features = padded_features
        elif len(features) > expected_shape:
            # Truncate to expected size
            features = features[:expected_shape]
        
        # Normalize features
        features = features.reshape(1, -1)
        try:
            features_normalized = self.processor.normalize_features(features)
        except:
            # If normalization fails, just use the features as is
            features_normalized = features
        
        return features_normalized.flatten()
    
    def predict_exercise(self, frame):
        """Predict the exercise being performed in the frame."""
        if self.exercise_classifier is None:
            return "no-exercise", 0.0
        
        # Preprocess the frame
        features = self.preprocess_frame_for_prediction(frame)
        
        if features is None:
            return "no-exercise", 0.0
        
        # Make prediction (reshape to batch format)
        features_batch = features.reshape(1, -1)
        
        try:
            prediction_probs = self.exercise_classifier.model.predict(features_batch, verbose=0)
            
            # Get the predicted class and confidence
            predicted_class = np.argmax(prediction_probs[0])
            confidence = np.max(prediction_probs[0])
            
            # Map class index to exercise name
            exercise_names = ['push-up', 'sit-up', 'squat', 'jumping-jack', 'no-exercise']
            exercise_name = exercise_names[predicted_class] if predicted_class < len(exercise_names) else 'unknown'
            
            return exercise_name, confidence
        except ValueError as e:
            print(f"Shape mismatch error during prediction: {e}")
            print(f"Features shape: {features_batch.shape}")
            print(f"Model input shape: {self.exercise_classifier.model.input_shape}")
            return "no-exercise", 0.0
        except Exception as e:
            print(f"Error during prediction: {e}")
            return "no-exercise", 0.0
    
    def draw_pose_landmarks(self, image, results):
        """Draw pose landmarks on the image."""
        mp_drawing = mp.solutions.drawing_utils
        mp_pose = mp.solutions.pose
        
        if results.pose_landmarks:
            mp_drawing.draw_landmarks(
                image, 
                results.pose_landmarks, 
                mp_pose.POSE_CONNECTIONS,
                mp_drawing.DrawingSpec(color=(0, 255, 0), thickness=2, circle_radius=2),
                mp_drawing.DrawingSpec(color=(0, 0, 255), thickness=2, circle_radius=2)
            )
    
    def run_demo(self):
        """Run the real-time exercise tracking demo."""
        print("Starting real-time exercise tracking demo...")
        print("Press 'q' to quit.")
        print("Perform exercises in front of your camera!")
        
        # Open webcam
        cap = cv2.VideoCapture(0)
        
        if not cap.isOpened():
            print("Error: Could not open webcam.")
            return
        
        frame_count = 0
        start_time = time.time()
        
        # Use a fixed delay to control frame rate and reduce flickering
        last_frame_time = time.time()
        
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            
            frame_count += 1
            
            # Control frame rate to reduce flickering
            current_time = time.time()
            if (current_time - last_frame_time) < 1.0/30:  # Target ~30 FPS
                continue
            last_frame_time = current_time
            
            # Flip the frame horizontally for a mirror effect
            frame = cv2.flip(frame, 1)
            
            # Process the frame with MediaPipe
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = self.pose.process(rgb_frame)
            
            # Draw pose landmarks
            self.draw_pose_landmarks(frame, results)
            
            # Predict the exercise every few frames to reduce computation
            if frame_count % 5 == 0:  # Process every 5th frame
                exercise_type, confidence = self.predict_exercise(frame)
                
                if confidence > 0.6:  # Only consider high-confidence predictions
                    # Detect exercise phase and count reps
                    new_rep, rep_count = self.detect_exercise_phase(results.pose_landmarks.landmark if results.pose_landmarks else [], exercise_type)
                    
                    # Update current exercise
                    if self.current_exercise != exercise_type:
                        self.previous_exercise = self.current_exercise
                        self.current_exercise = exercise_type
                    
                    # Display rep count if it's a new rep
                    if new_rep:
                        cv2.putText(frame, f'NEW REP! Count: {rep_count}', 
                                  (50, 100), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 255), 2, cv2.LINE_AA)
                else:
                    exercise_type = "no-exercise"
            
            # Display information on frame
            cv2.putText(frame, f'Exercise: {self.current_exercise or "detecting..."}', 
                      (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            
            cv2.putText(frame, f'Confidence: {confidence:.2f}' if 'confidence' in locals() else 'Confidence: --', 
                      (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            
            # Display repetition counts
            y_offset = 90
            for exercise, count in self.rep_counts.items():
                color = (0, 255, 255) if exercise == self.current_exercise else (200, 200, 200)
                cv2.putText(frame, f'{exercise}: {count}', (10, y_offset), 
                          cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
                y_offset += 30
            
            # Add instructions
            cv2.putText(frame, "Perform exercises in view", 
                      (frame.shape[1]//2 - 120, frame.shape[0] - 40), 
                      cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
            
            # Show the frame
            cv2.imshow('Real-time Exercise Tracker', frame)
            
            # Use a consistent key wait time to help with flickering
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                break
        
        # Release resources
        cap.release()
        cv2.destroyAllWindows()
        
        # Print session summary
        elapsed_time = time.time() - start_time
        print(f"\nSession Summary:")
        print(f"Duration: {elapsed_time:.2f} seconds")
        print(f"Frames processed: {frame_count}")
        print(f"Average FPS: {frame_count / elapsed_time:.2f}")
        print("Repetitions counted:")
        for exercise, count in self.rep_counts.items():
            if count > 0:
                print(f"  {exercise.capitalize()}: {count}")
        
        print("\nDemo completed!")

def main():
    tracker = RealTimeExerciseTracker()
    tracker.run_demo()

if __name__ == "__main__":
    main()