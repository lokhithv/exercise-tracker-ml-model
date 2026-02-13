"""
Script for real-time exercise tracking using the model trained with real dataset
"""
import cv2
import numpy as np
import time
import os
import joblib
from sklearn.preprocessing import StandardScaler
import tensorflow as tf
from models.exercise_classifier import ExerciseClassifier
from utils.data_processor import DataProcessor
import mediapipe as mp

class RealTimeExerciseTrackerWithRealModel:
    def __init__(self, model_path="real_exercise_tracking_model.h5", scaler_path='scaler.pkl', label_encoder_path='label_encoder.pkl'):
        self.model_path = model_path
        self.scaler_path = scaler_path
        self.label_encoder_path = label_encoder_path
        self.processor = DataProcessor()
        self.exercise_classifier = None
        self.scaler = None
        self.label_encoder = None
        
        # Initialize repetition counting
        self.rep_counts = {}
        self.current_exercise = None
        self.exercise_start_time = None
        self.previous_exercise = None
        self.rep_timing = []  # Store timing of repetitions
        
        # Initialize MediaPipe Pose for pose estimation using the legacy API
        try:
            self.pose = mp.solutions.pose.Pose(
                static_image_mode=False,
                model_complexity=1,
                enable_segmentation=False,
                min_detection_confidence=0.5,
                min_tracking_confidence=0.5
            )
            print("MediaPipe pose detector initialized successfully")
        except Exception as e:
            print(f"Warning: Could not initialize MediaPipe pose detector: {e}")
            self.pose = None
        
        # Exercise phase tracking (for counting reps)
        self.exercise_phase = None  # 'up', 'down', or None
        self.exercise_phase_previous = None  # Previous phase for transition detection
        self.phase_transition_count = 0
        self.last_phase_change_time = time.time()
        
        # Load the trained model and preprocessing components
        self.load_trained_model()
        
        # Exercise-specific thresholds for rep counting - adjusted for better sensitivity
        self.exercise_thresholds = {
            'pushups_up': {'min_change_time': 0.3, 'angle_threshold': 15},
            'pushups_down': {'min_change_time': 0.3, 'angle_threshold': 15},
            'situp_up': {'min_change_time': 0.5, 'angle_threshold': 10},
            'situp_down': {'min_change_time': 0.5, 'angle_threshold': 10},
            'squats_up': {'min_change_time': 0.4, 'angle_threshold': 20},
            'squats_down': {'min_change_time': 0.4, 'angle_threshold': 20},
            'jumping_jacks_up': {'min_change_time': 0.2, 'angle_threshold': 8},
            'jumping_jacks_down': {'min_change_time': 0.2, 'angle_threshold': 8},
            'pullups_up': {'min_change_time': 0.5, 'angle_threshold': 12},
            'pullups_down': {'min_change_time': 0.5, 'angle_threshold': 12}
        }
        
        # Initialize rep counts for all exercise types
        for exercise in self.exercise_thresholds.keys():
            self.rep_counts[exercise] = 0
    
    def load_trained_model(self):
        """Load the pre-trained exercise classification model with scaler and label encoder."""
        # Load the trained model
        if os.path.exists(self.model_path):
            print(f"Loading model from {self.model_path}")
            try:
                # Load the trained model
                # Since we need the input shape and number of classes, we'll initialize a new classifier
                # and then load the weights
                self.exercise_classifier = ExerciseClassifier(input_shape=(99,), num_classes=10)  # Based on our training
                self.exercise_classifier.model = tf.keras.models.load_model(self.model_path)
                print("Model loaded successfully!")
            except Exception as e:
                print(f"Error loading model: {e}")
                print("Using a randomly initialized model for demo purposes")
                self.exercise_classifier = ExerciseClassifier(input_shape=(99,), num_classes=10)
        else:
            print(f"Model file {self.model_path} not found. Using a randomly initialized model for demo.")
            self.exercise_classifier = ExerciseClassifier(input_shape=(99,), num_classes=10)
        
        # Load the scaler
        if os.path.exists(self.scaler_path):
            print(f"Loading scaler from {self.scaler_path}")
            try:
                self.scaler = joblib.load(self.scaler_path)
                print("Scaler loaded successfully!")
            except Exception as e:
                print(f"Error loading scaler: {e}")
                self.scaler = StandardScaler()  # Fallback
        else:
            print(f"Scaler file {self.scaler_path} not found. Using a new scaler.")
            self.scaler = StandardScaler()
        
        # Load the label encoder
        if os.path.exists(self.label_encoder_path):
            print(f"Loading label encoder from {self.label_encoder_path}")
            try:
                self.label_encoder = joblib.load(self.label_encoder_path)
                print("Label encoder loaded successfully!")
                print(f"Classes: {self.label_encoder.classes_}")
            except Exception as e:
                print(f"Error loading label encoder: {e}")
                # We'll try to create a fallback based on known exercise types
                self.label_encoder = None
        else:
            print(f"Label encoder file {self.label_encoder_path} not found.")
            self.label_encoder = None
    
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
        """Detect the phase of the exercise to count repetitions - improved real-time version."""
        if not landmarks:
            return False, 0
        
        # Reset detection if we haven't seen this exercise recently
        current_time = time.time()
        if hasattr(self, '_last_detection_time'):
            if current_time - self._last_detection_time > 2.0:  # Reset after 2 seconds of no detection
                self.exercise_phase = None
                self.exercise_phase_previous = None
        self._last_detection_time = current_time
        
        # Simplified phase detection for better real-time performance
        if 'pushups' in exercise_type:
            try:
                # Use shoulder-elbow-wrist angle for pushups
                left_shoulder = landmarks[mp.solutions.pose.PoseLandmark.LEFT_SHOULDER]
                left_elbow = landmarks[mp.solutions.pose.PoseLandmark.LEFT_ELBOW] 
                left_wrist = landmarks[mp.solutions.pose.PoseLandmark.LEFT_WRIST]
                
                arm_angle = self.calculate_angle(left_shoulder, left_elbow, left_wrist)
                
                # More robust phase detection
                if arm_angle > 150:  # Arms nearly straight
                    current_phase = 'up'
                elif arm_angle < 100:  # Arms bent
                    current_phase = 'down'
                else:
                    return False, 0  # Unclear phase
                
                # Check for clean phase transition
                if self.exercise_phase != current_phase:
                    # Only count if we have a clear previous phase
                    if self.exercise_phase is not None:
                        # Transition from down to up = completed rep
                        if self.exercise_phase == 'down' and current_phase == 'up':
                            self.rep_counts['pushups_up'] += 1
                            self.rep_timing.append(current_time)
                            self.exercise_phase_previous = self.exercise_phase
                            self.exercise_phase = current_phase
                            return True, self.rep_counts['pushups_up']
                    
                    # Update phase tracking
                    self.exercise_phase_previous = self.exercise_phase
                    self.exercise_phase = current_phase
                    
            except (IndexError, AttributeError, KeyError):
                pass
                
        elif 'squats' in exercise_type:
            try:
                # Use hip-knee-ankle angle for squats
                left_hip = landmarks[mp.solutions.pose.PoseLandmark.LEFT_HIP]
                left_knee = landmarks[mp.solutions.pose.PoseLandmark.LEFT_KNEE]
                left_ankle = landmarks[mp.solutions.pose.PoseLandmark.LEFT_ANKLE]
                
                leg_angle = self.calculate_angle(left_hip, left_knee, left_ankle)
                
                # More robust phase detection for squats
                if leg_angle > 160:  # Legs nearly straight (standing)
                    current_phase = 'up'
                elif leg_angle < 120:  # Legs bent (squatting)
                    current_phase = 'down'
                else:
                    return False, 0  # Unclear phase
                
                # Check for clean phase transition
                if self.exercise_phase != current_phase:
                    # Only count if we have a clear previous phase
                    if self.exercise_phase is not None:
                        # Transition from down to up = completed rep
                        if self.exercise_phase == 'down' and current_phase == 'up':
                            self.rep_counts['squats_up'] += 1
                            self.rep_timing.append(current_time)
                            self.exercise_phase_previous = self.exercise_phase
                            self.exercise_phase = current_phase
                            return True, self.rep_counts['squats_up']
                    
                    # Update phase tracking
                    self.exercise_phase_previous = self.exercise_phase
                    self.exercise_phase = current_phase
                    
            except (IndexError, AttributeError, KeyError):
                pass
        
        return False, 0
    
    def preprocess_frame_for_prediction(self, image):
        """Preprocess a frame for model prediction."""
        # Extract pose features using the DataProcessor
        features = self.processor.extract_pose_features(image)
        
        if features is None:
            # If MediaPipe fails, return a zero vector with the expected size
            return np.zeros(99)  # Based on our model's input size
        
        # Make sure features have the right shape (99 features based on our training)
        if len(features) != 99:
            if len(features) > 99:
                features = features[:99]
            else:
                # Pad with zeros if too short
                features = np.pad(features, (0, 99 - len(features)), 'constant')
        
        # Normalize features using the loaded scaler
        if self.scaler is not None:
            try:
                features_normalized = self.scaler.transform(features.reshape(1, -1))
            except ValueError:
                # If scaler has wrong dimensions, use fallback normalization
                features_normalized = self.processor.normalize_features(features.reshape(1, -1))
        else:
            # Fallback normalization
            features_normalized = self.processor.normalize_features(features.reshape(1, -1))
        
        return features_normalized.flatten()
    
    def predict_exercise(self, frame):
        """Predict the exercise being performed in the frame."""
        if self.exercise_classifier is None:
            return "no-exercise", 0.0
        
        # Preprocess the frame
        features = self.preprocess_frame_for_prediction(frame)
        
        if features is None or len(features) == 0:
            return "no-exercise", 0.0
        
        # Make sure features have the right shape (99 features based on our training)
        if len(features) != 99:
            if len(features) > 99:
                features = features[:99]
            else:
                # Pad with zeros if too short
                features = np.pad(features, (0, 99 - len(features)), 'constant')
        
        # Make prediction (reshape to batch format)
        features_batch = features.reshape(1, -1)
        
        try:
            prediction_probs = self.exercise_classifier.model.predict(features_batch, verbose=0)
            
            # Get the predicted class and confidence
            predicted_class = np.argmax(prediction_probs[0])
            confidence = np.max(prediction_probs[0])
            
            # Map class index to exercise name using the label encoder
            if self.label_encoder is not None:
                try:
                    exercise_name = self.label_encoder.inverse_transform([predicted_class])[0]
                except IndexError:
                    exercise_name = f"unknown_class_{predicted_class}"
            else:
                # Fallback mapping based on our known classes
                exercise_names = ['jumping_jacks_down', 'jumping_jacks_up', 'pullups_down', 'pullups_up',
                                 'pushups_down', 'pushups_up', 'situp_down', 'situp_up', 'squats_down',
                                 'squats_up']
                exercise_name = exercise_names[predicted_class] if predicted_class < len(exercise_names) else f"unknown_class_{predicted_class}"
            
            return exercise_name, confidence
        except Exception as e:
            print(f"Error during prediction: {e}")
            return "no-exercise", 0.0
    
    def draw_pose_landmarks(self, image, results):
        """Draw pose landmarks on the image using the legacy API."""
        # Use MediaPipe's drawing utilities for the legacy API
        if results.pose_landmarks:
            mp.solutions.drawing_utils.draw_landmarks(
                image,
                results.pose_landmarks,
                mp.solutions.pose.POSE_CONNECTIONS,
                mp.solutions.drawing_utils.DrawingSpec(color=(0, 255, 0), thickness=2, circle_radius=2),
                mp.solutions.drawing_utils.DrawingSpec(color=(0, 0, 255), thickness=2, circle_radius=2)
            )
    
    def run_demo(self):
        """Run the real-time exercise tracking demo."""
        print("Starting real-time exercise tracking demo with REAL dataset model...")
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
        
        # MediaPipe pose detector already initialized in __init__
        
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
            
            # Process the frame with MediaPipe if available
            results = None
            if self.pose is not None:
                try:
                    # Convert BGR to RGB for MediaPipe
                    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                    results = self.pose.process(rgb_frame)
                    
                    # Draw pose landmarks
                    self.draw_pose_landmarks(frame, results)
                except Exception as e:
                    print(f"Error processing pose: {e}")
            
            # Process every frame for maximum real-time responsiveness
            exercise_type, confidence = self.predict_exercise(frame)
            
            if confidence > 0.3:  # Lower threshold for real-time tracking
                    # Detect exercise phase and count reps
                    new_rep, rep_count = self.detect_exercise_phase(results.pose_landmarks.landmark if results and results.pose_landmarks else [], exercise_type)
                    
                    # Update current exercise - only use the main exercise name without the up/down phase
                    exercise_main_name = exercise_type.split('_')[0] if '_' in exercise_type else exercise_type
                    if self.current_exercise != exercise_main_name:
                        self.previous_exercise = self.current_exercise
                        self.current_exercise = exercise_main_name
                    
                    # Display rep count if it's a new rep
                    if new_rep:
                        cv2.putText(frame, f'NEW REP! Count: {rep_count}', 
                                  (50, 100), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 255), 2, cv2.LINE_AA)
            else:
                exercise_type = "no-exercise"
            
            # Display information on frame - confidence removed
            cv2.putText(frame, f'Exercise: {self.current_exercise or "detecting..."}', 
                      (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            
            # Display repetition counts for all exercises
            y_offset = 60  # Starting position below exercise name
            # Show all major exercise types with their counts
            all_exercises = ['pushups', 'squats', 'situp', 'jumping_jacks', 'pullups']
            for exercise in all_exercises:
                # Get the up phase count (represents completed reps)
                up_count = self.rep_counts.get(f'{exercise}_up', 0)
                
                # Highlight currently detected exercise
                if self.current_exercise and exercise in self.current_exercise:
                    color = (0, 255, 255)  # Yellow for active exercise
                else:
                    color = (200, 200, 200)  # Gray for inactive exercises
                
                # Display exercise name and count
                cv2.putText(frame, f'{exercise}: {up_count}', (10, y_offset), 
                          cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
                y_offset += 25  # Space between exercises
            
            # Add instructions
            cv2.putText(frame, "Perform exercises in view", 
                      (frame.shape[1]//2 - 120, frame.shape[0] - 40), 
                      cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
            
            # Show the frame
            cv2.imshow('Real-time Exercise Tracker (REAL Dataset Model)', frame)
            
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
                print(f"  {exercise}: {count}")
        
        print("\nDemo completed!")

def main():
    tracker = RealTimeExerciseTrackerWithRealModel()
    tracker.run_demo()

if __name__ == "__main__":
    main()