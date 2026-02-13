"""
Prediction interface for the exercise tracking ML model
Provides real-time exercise detection and counting functionality
"""
import numpy as np
import cv2
import argparse
import time
import os
import mediapipe as mp
from models.exercise_classifier import ExerciseClassifier, RepetitionCounter
from utils.data_processor import DataProcessor
import tensorflow as tf
import json

class ExerciseTrackerInterface:
    def __init__(self, model_path=None):
        self.model_path = model_path
        self.processor = DataProcessor()
        self.repetition_counter = RepetitionCounter()
        self.exercise_classifier = None
        self.current_exercise_sequence = []
        self.rep_counts = {'push-up': 0, 'sit-up': 0, 'squat': 0, 'jumping-jack': 0}
        self.current_exercise = None
        self.exercise_start_time = None
        
        # Initialize MediaPipe components for the legacy API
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
        
        # For drawing, we'll need to implement our own drawing functions or use OpenCV
        self.mp_drawing = None  # Not available in new MediaPipe API
        
        # Load the trained model
        self.load_model()
    
    def load_model(self):
        """Load the trained exercise classification model."""
        model_path = self.model_path or "exercise_tracking_model.h5"
        if os.path.exists(model_path):
            print(f"Loading model from {model_path}")
            try:
                # Load the trained model
                self.exercise_classifier = ExerciseClassifier()
                self.exercise_classifier.model = tf.keras.models.load_model(model_path)
                print("Model loaded successfully")
            except Exception as e:
                print(f"Error loading model: {e}")
                print("Initializing new model")
                self.exercise_classifier = ExerciseClassifier()
        else:
            print(f"Model file {model_path} not found, initializing new model")
            self.exercise_classifier = ExerciseClassifier()
    
    def preprocess_frame(self, image):
        """Preprocess a single frame for model inference."""
        # Extract pose features
        features = self.processor.extract_pose_features(image)
        
        if features is None:
            return None
            
        # Get the expected input shape from the model
        expected_shape = self.exercise_classifier.model.input_shape[1]
        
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
    
    def predict_exercise_from_frame(self, frame):
        """Predict exercise from a single frame."""
        if self.exercise_classifier is None:
            return "no-exercise", 0.0
        
        # Preprocess the frame
        features = self.preprocess_frame(frame)
        
        if features is None:
            return "no-exercise", 0.0
        
        # Make prediction (reshape to batch format)
        features_batch = features.reshape(1, -1)
        try:
            prediction_probs = self.exercise_classifier.model.predict(features_batch)
        except ValueError as e:
            print(f"Shape mismatch error: {e}")
            print(f"Features shape: {features_batch.shape}")
            print(f"Model input shape: {self.exercise_classifier.model.input_shape}")
            return "no-exercise", 0.0
        
        # Get the predicted class and confidence
        predicted_class = np.argmax(prediction_probs[0])
        confidence = np.max(prediction_probs[0])
        
        # Map class index to exercise name
        exercise_names = ['push-up', 'sit-up', 'squat', 'jumping-jack', 'no-exercise']
        exercise_name = exercise_names[predicted_class] if predicted_class < len(exercise_names) else 'unknown'
        
        return exercise_name, confidence
    
    def update_repetition_count(self, exercise_type, confidence):
        """Update repetition count based on exercise detection."""
        if confidence < 0.7:  # Only count if confidence is high enough
            return False
            
        if exercise_type in self.rep_counts and exercise_type != 'no-exercise':
            # Check if this is a new repetition (transition from no-exercise to exercise)
            if self.current_exercise != exercise_type:
                # If we were in a different exercise, reset the timer
                if self.current_exercise and self.current_exercise != 'no-exercise':
                    self.exercise_start_time = time.time()
                
                self.current_exercise = exercise_type
                self.exercise_start_time = time.time()
            elif self.current_exercise == exercise_type and time.time() - self.exercise_start_time > 1.0:
                # Count a repetition after holding the pose for a certain time
                # In a real implementation, this would analyze movement patterns
                self.rep_counts[exercise_type] += 1
                self.exercise_start_time = time.time()
                return True
        
        return False
    
    def process_video_stream(self, source=0):
        """Process video stream from webcam or video file."""
        cap = cv2.VideoCapture(source)
        
        if not cap.isOpened():
            print("Error: Could not open video stream")
            return
        
        print("Starting exercise tracking. Press 'q' to quit.")
        
        frame_count = 0
        prediction_interval = 2  # Process every 2nd frame to improve performance
        
        # Set optimal FPS for smooth display
        cap.set(cv2.CAP_PROP_FPS, 30)
        
        # Use a fixed delay to control frame rate and reduce flickering
        import time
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
            
            # Only process every nth frame to reduce computational load
            if frame_count % prediction_interval != 0:
                # Still display the frame but don't process it
                cv2.imshow('Exercise Tracker', frame)
                
                # Exit on 'q' key press
                if cv2.waitKey(1) & 0xFF == ord('q'):
                    break
                continue
            
            # Predict exercise from frame
            exercise_type, confidence = self.predict_exercise_from_frame(frame)
            
            # Draw pose landmarks using the legacy MediaPipe API
            if self.pose is not None:
                try:
                    # Convert BGR to RGB for MediaPipe
                    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                    results = self.pose.process(rgb_frame)
                    
                    # Draw landmarks using MediaPipe's drawing utilities
                    if results.pose_landmarks:
                        mp.solutions.drawing_utils.draw_landmarks(
                            frame,
                            results.pose_landmarks,
                            mp.solutions.pose.POSE_CONNECTIONS,
                            mp.solutions.drawing_utils.DrawingSpec(color=(0, 255, 0), thickness=2, circle_radius=2),
                            mp.solutions.drawing_utils.DrawingSpec(color=(0, 0, 255), thickness=2, circle_radius=2)
                        )
                except Exception as e:
                    print(f"Warning: Error processing pose landmarks: {e}")
            
            # Update repetition count
            new_rep = self.update_repetition_count(exercise_type, confidence)
            
            # Display information on frame
            cv2.putText(frame, f'Exercise: {exercise_type}', (10, 30), 
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
            cv2.putText(frame, f'Confidence: {confidence:.2f}', (10, 70), 
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
            
            # Display repetition counts
            y_offset = 110
            for exercise, count in self.rep_counts.items():
                color = (0, 255, 255) if exercise == exercise_type else (255, 255, 255)
                cv2.putText(frame, f'{exercise}: {count}', (10, y_offset), 
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
                y_offset += 30
            
            if new_rep:
                cv2.putText(frame, 'REP COUNTED!', (frame.shape[1]//2 - 100, frame.shape[0]//2), 
                            cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 3)
            
            # Show the frame with reduced flickering
            cv2.imshow('Exercise Tracker', frame)
            
            # Use a consistent key wait time to help with flickering
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                break
        
        # Release resources
        cap.release()
        cv2.destroyAllWindows()
    
    def process_video_file(self, video_path, output_path=None):
        """Process a video file and output results."""
        cap = cv2.VideoCapture(video_path)
        
        if not cap.isOpened():
            print(f"Error: Could not open video file {video_path}")
            return
        
        # Get video properties
        fps = cap.get(cv2.CAP_PROP_FPS)
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        
        # Set up video writer if output path provided
        out = None
        if output_path:
            fourcc = cv2.VideoWriter_fourcc(*'mp4v')
            out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
        
        frame_count = 0
        all_predictions = []
        
        print(f"Processing video: {video_path}")
        print(f"Total frames: {total_frames}, FPS: {fps}")
        
        # Use a fixed delay to control frame rate and reduce flickering
        import time
        last_frame_time = time.time()
        
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            
            # Control frame rate to reduce flickering
            current_time = time.time()
            if (current_time - last_frame_time) < 1.0/fps:  # Maintain original FPS
                continue
            last_frame_time = current_time
            
            # Predict exercise from frame
            exercise_type, confidence = self.predict_exercise_from_frame(frame)
            
            # Store prediction
            all_predictions.append({
                'frame': frame_count,
                'timestamp': frame_count / fps,
                'exercise': exercise_type,
                'confidence': float(confidence)
            })
            
            # Draw pose landmarks using the legacy MediaPipe API
            if self.pose is not None:
                try:
                    # Convert BGR to RGB for MediaPipe
                    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                    results = self.pose.process(rgb_frame)
                    
                    # Draw landmarks using MediaPipe's drawing utilities
                    if results.pose_landmarks:
                        mp.solutions.drawing_utils.draw_landmarks(
                            frame,
                            results.pose_landmarks,
                            mp.solutions.pose.POSE_CONNECTIONS,
                            mp.solutions.drawing_utils.DrawingSpec(color=(0, 255, 0), thickness=2, circle_radius=2),
                            mp.solutions.drawing_utils.DrawingSpec(color=(0, 0, 255), thickness=2, circle_radius=2)
                        )
                except Exception as e:
                    print(f"Warning: Error processing pose landmarks: {e}")
            
            # Update repetition count
            new_rep = self.update_repetition_count(exercise_type, confidence)
            
            # Display information on frame
            cv2.putText(frame, f'Frame: {frame_count}', (10, 30), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            cv2.putText(frame, f'Exercise: {exercise_type}', (10, 60), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            cv2.putText(frame, f'Conf: {confidence:.2f}', (10, 90), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            
            # Display repetition counts
            y_offset = 120
            for exercise, count in self.rep_counts.items():
                cv2.putText(frame, f'{exercise}: {count}', (10, y_offset), 
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
                y_offset += 30
            
            if new_rep:
                cv2.putText(frame, 'REP!', (width//2 - 30, height//2), 
                            cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 0, 255), 3)
            
            # Write frame to output if specified
            if out:
                out.write(frame)
            
            # Show the frame for video preview
            cv2.imshow('Exercise Tracker - Processing', frame)
            
            # Use a consistent key wait time to help with flickering
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                break
            
            frame_count += 1
            
            # Print progress
            if frame_count % 30 == 0:
                print(f"Processed {frame_count}/{total_frames} frames ({100*frame_count/total_frames:.1f}%)")
        
        # Release resources
        cap.release()
        if out:
            out.release()
        
        print(f"Video processing completed. Total repetitions: {sum(self.rep_counts.values())}")
        
        # Save predictions to JSON
        output_json = video_path.replace('.mp4', '_predictions.json').replace('.avi', '_predictions.json')
        with open(output_json, 'w') as f:
            json.dump(all_predictions, f, indent=2)
        
        print(f"Predictions saved to {output_json}")
        
        return all_predictions
    
    def get_summary_statistics(self):
        """Get summary statistics of the tracked exercises."""
        total_reps = sum(self.rep_counts.values())
        
        stats = {
            'total_repetitions': total_reps,
            'exercise_breakdown': dict(self.rep_counts),
            'current_exercise': self.current_exercise,
            'session_duration': time.time() - self.exercise_start_time if self.exercise_start_time else 0
        }
        
        return stats

def main():
    parser = argparse.ArgumentParser(description='Exercise Tracking Interface')
    parser.add_argument('--source', type=str, default='0', 
                        help='Video source: 0 for webcam, or path to video file')
    parser.add_argument('--model-path', type=str, default='exercise_tracking_model.h5',
                        help='Path to the trained model file')
    parser.add_argument('--output', type=str, default=None,
                        help='Output video path (optional)')
    
    args = parser.parse_args()
    
    # Initialize the exercise tracker
    tracker = ExerciseTrackerInterface(model_path=args.model_path)
    
    # Determine if source is webcam or video file
    if args.source.isdigit():
        # Webcam source
        source = int(args.source)
        tracker.process_video_stream(source)
    else:
        # Video file source
        tracker.process_video_file(args.source, args.output)
        
        # Print summary statistics
        stats = tracker.get_summary_statistics()
        print("\nSession Summary:")
        print(f"Total Repetitions: {stats['total_repetitions']}")
        print(f"Exercise Breakdown: {stats['exercise_breakdown']}")
        print(f"Session Duration: {stats['session_duration']:.2f}s")

if __name__ == "__main__":
    main()