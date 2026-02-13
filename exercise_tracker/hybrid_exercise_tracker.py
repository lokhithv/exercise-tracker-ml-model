"""
Hybrid Exercise Tracker - Combines ML detection with geometric verification
Uses the trained model as primary detector but validates with angle-based logic
"""
import cv2
import numpy as np
import time
import os
import joblib
import tensorflow as tf
from models.exercise_classifier import ExerciseClassifier
from utils.data_processor import DataProcessor
import mediapipe as mp

class HybridExerciseTracker:
    def __init__(self):
        # Initialize components
        self.processor = DataProcessor()
        self.pose = mp.solutions.pose.Pose(
            static_image_mode=False,
            model_complexity=1,
            enable_segmentation=False,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5
        )
        
        # Load trained model
        self.model = None
        self.scaler = None
        self.label_encoder = None
        self.load_model_components()
        
        # Exercise tracking
        self.exercise_counts = {'pushups': 0, 'squats': 0, 'situp': 0, 'jumping_jacks': 0, 'pullups': 0}
        self.current_exercise = None
        self.repetition_phases = {}
        self.angle_history = []
        
        # Initialize phase tracking
        for exercise in self.exercise_counts.keys():
            self.repetition_phases[exercise] = {'current': None, 'previous': None, 'last_change': time.time()}
    
    def load_model_components(self):
        """Load the trained model and preprocessing components."""
        model_path = "real_exercise_tracking_model.h5"
        scaler_path = "scaler.pkl"
        label_encoder_path = "label_encoder.pkl"
        
        try:
            if os.path.exists(model_path):
                self.model = tf.keras.models.load_model(model_path)
                print("ML Model loaded successfully")
            else:
                print("ML Model not found - using geometry-only detection")
                self.model = None
                
            if os.path.exists(scaler_path):
                self.scaler = joblib.load(scaler_path)
                
            if os.path.exists(label_encoder_path):
                self.label_encoder = joblib.load(label_encoder_path)
                
        except Exception as e:
            print(f"Error loading model components: {e}")
            self.model = None
    
    def calculate_angle(self, landmark1, landmark2, landmark3):
        """Calculate angle between three landmarks."""
        try:
            x1, y1 = landmark1.x, landmark1.y
            x2, y2 = landmark2.x, landmark2.y  
            x3, y3 = landmark3.x, landmark3.y
            
            angle = np.arctan2(y3-y2, x3-x2) - np.arctan2(y1-y2, x1-x2)
            angle = np.abs(angle * 180.0 / np.pi)
            
            if angle > 180:
                angle = 360 - angle
            return angle
        except:
            return None
    
    def preprocess_frame(self, image):
        """Extract features for ML model."""
        features = self.processor.extract_pose_features(image)
        if features is None or len(features) != 99:
            return None
            
        if self.scaler is not None:
            try:
                features = self.scaler.transform(features.reshape(1, -1)).flatten()
            except:
                pass
        return features
    
    def predict_with_ml(self, frame):
        """Get ML prediction."""
        if self.model is None:
            return None, 0.0
            
        features = self.preprocess_frame(frame)
        if features is None:
            return None, 0.0
            
        try:
            prediction = self.model.predict(features.reshape(1, -1), verbose=0)
            predicted_class = np.argmax(prediction[0])
            confidence = np.max(prediction[0])
            
            if self.label_encoder is not None:
                exercise_name = self.label_encoder.inverse_transform([predicted_class])[0]
                return exercise_name, confidence
        except:
            pass
            
        return None, 0.0
    
    def geometric_verification(self, landmarks, ml_prediction):
        """Verify ML prediction with geometric analysis."""
        if not landmarks:
            return ml_prediction, 0.7  # Return ML prediction with moderate confidence
            
        try:
            # Analyze key angles
            angles = {}
            
            # Arm angles for pushups
            left_shoulder = landmarks[mp.solutions.pose.PoseLandmark.LEFT_SHOULDER]
            left_elbow = landmarks[mp.solutions.pose.PoseLandmark.LEFT_ELBOW]
            left_wrist = landmarks[mp.solutions.pose.PoseLandmark.LEFT_WRIST]
            arm_angle = self.calculate_angle(left_shoulder, left_elbow, left_wrist)
            
            # Leg angles for squats
            left_hip = landmarks[mp.solutions.pose.PoseLandmark.LEFT_HIP]
            left_knee = landmarks[mp.solutions.pose.PoseLandmark.LEFT_KNEE]
            left_ankle = landmarks[mp.solutions.pose.PoseLandmark.LEFT_ANKLE]
            leg_angle = self.calculate_angle(left_hip, left_knee, left_ankle)
            
            angles['arm'] = arm_angle
            angles['leg'] = leg_angle
            
            # Geometric verification logic
            geometric_prediction = None
            geo_confidence = 0.0
            
            # Pushup verification
            if arm_angle is not None:
                if arm_angle < 100:  # Bent arms
                    geometric_prediction = 'pushups_down'
                    geo_confidence = 0.9 if ml_prediction and 'pushups' in ml_prediction else 0.6
                elif arm_angle > 150:  # Straight arms
                    geometric_prediction = 'pushups_up'
                    geo_confidence = 0.9 if ml_prediction and 'pushups' in ml_prediction else 0.6
            
            # Squat verification
            if leg_angle is not None and geometric_prediction is None:
                if leg_angle < 120:  # Bent legs
                    geometric_prediction = 'squats_down'
                    geo_confidence = 0.9 if ml_prediction and 'squats' in ml_prediction else 0.6
                elif leg_angle > 160:  # Straight legs
                    geometric_prediction = 'squats_up'
                    geo_confidence = 0.9 if ml_prediction and 'squats' in ml_prediction else 0.6
            
            # Weighted decision: trust geometric analysis more for clear movements
            if geometric_prediction and geo_confidence > 0.7:
                return geometric_prediction, geo_confidence
            elif ml_prediction:
                return ml_prediction, 0.5  # Lower confidence for ML-only prediction
                
        except (IndexError, AttributeError):
            pass
            
        return ml_prediction, 0.3 if ml_prediction else 0.0
    
    def detect_exercise_hybrid(self, frame, landmarks):
        """Hybrid detection combining ML and geometry."""
        # Get ML prediction
        ml_exercise, ml_confidence = self.predict_with_ml(frame)
        
        # Verify with geometric analysis
        final_exercise, final_confidence = self.geometric_verification(landmarks, ml_exercise)
        
        # Extract phase information
        phase_info = {'phase': 'unknown', 'confidence': final_confidence}
        
        if final_exercise:
            if '_up' in final_exercise:
                phase_info['phase'] = 'up'
                phase_info['exercise_base'] = final_exercise.replace('_up', '')
            elif '_down' in final_exercise:
                phase_info['phase'] = 'down'
                phase_info['exercise_base'] = final_exercise.replace('_down', '')
            else:
                phase_info['exercise_base'] = final_exercise
        
        return phase_info['exercise_base'] if 'exercise_base' in phase_info else None, phase_info
    
    def update_repetition_count(self, exercise, phase_info):
        """Smart repetition counting with hysteresis."""
        if not exercise or not phase_info:
            return False
            
        current_phase = phase_info.get('phase')
        if current_phase not in ['up', 'down']:
            return False
            
        # Get exercise base name
        exercise_base = exercise.rstrip('s')  # Remove plural
        
        if exercise_base not in self.repetition_phases:
            return False
            
        # Update phase tracking with timing constraint
        current_time = time.time()
        last_change = self.repetition_phases[exercise_base]['last_change']
        
        # Only update if enough time has passed (debouncing)
        if current_time - last_change < 0.5:  # 500ms minimum between phase changes
            return False
            
        previous_phase = self.repetition_phases[exercise_base]['previous']
        current_stored_phase = self.repetition_phases[exercise_base]['current']
        
        # Update phases
        if current_phase != current_stored_phase:
            self.repetition_phases[exercise_base]['previous'] = current_stored_phase
            self.repetition_phases[exercise_base]['current'] = current_phase
            self.repetition_phases[exercise_base]['last_change'] = current_time
            
            # Count repetition: down → up transition
            if (previous_phase == 'down' and current_phase == 'up' and 
                current_stored_phase == 'up'):
                full_exercise_name = exercise_base + ('s' if not exercise_base.endswith('s') else '')
                if full_exercise_name in self.exercise_counts:
                    self.exercise_counts[full_exercise_name] += 1
                    return True
                    
        return False
    
    def run_hybrid_tracking(self):
        """Main hybrid tracking loop."""
        print("Starting Hybrid Exercise Tracker (ML + Geometry)")
        print("Press 'q' to quit")
        
        cap = cv2.VideoCapture(0)
        if not cap.isOpened():
            print("Error: Could not open webcam")
            return
            
        frame_count = 0
        last_rep_notification = time.time()
        
        while True:
            ret, frame = cap.read()
            if not ret:
                break
                
            frame_count += 1
            
            # Mirror frame
            frame = cv2.flip(frame, 1)
            
            # Process with MediaPipe
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = self.pose.process(rgb_frame)
            
            # Draw landmarks
            if results.pose_landmarks:
                mp.solutions.drawing_utils.draw_landmarks(
                    frame, results.pose_landmarks, mp.solutions.pose.POSE_CONNECTIONS
                )
            
            # Hybrid detection
            detected_exercise, phase_info = self.detect_exercise_hybrid(
                frame, results.pose_landmarks.landmark if results.pose_landmarks else None
            )
            
            # Update repetition counting
            new_rep = False
            if detected_exercise and phase_info.get('confidence', 0) > 0.4:
                new_rep = self.update_repetition_count(detected_exercise, phase_info)
                self.current_exercise = detected_exercise
            
            # Display information
            cv2.putText(frame, f"Current: {self.current_exercise or 'None'}", 
                       (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            
            # Display counts
            y_offset = 60
            for exercise, count in self.exercise_counts.items():
                color = (0, 255, 255) if exercise == self.current_exercise else (200, 200, 200)
                cv2.putText(frame, f"{exercise}: {count}", (10, y_offset), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
                y_offset += 25
            
            # Show NEW REP notification
            if new_rep:
                last_rep_notification = time.time()
                
            if time.time() - last_rep_notification < 1.0:
                cv2.putText(frame, "NEW REP!", (frame.shape[1]//2-80, frame.shape[0]//2),
                           cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 0, 255), 3)
            
            # Instructions
            cv2.putText(frame, "Hybrid Tracker - Clear movements work best", 
                       (10, frame.shape[0]-20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
            
            # Show frame
            cv2.imshow('Hybrid Exercise Tracker', frame)
            
            # Exit on 'q'
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
        
        # Cleanup
        cap.release()
        cv2.destroyAllWindows()
        
        # Print summary
        print("\nSession Summary:")
        total_reps = sum(self.exercise_counts.values())
        print(f"Total repetitions: {total_reps}")
        for exercise, count in self.exercise_counts.items():
            if count > 0:
                print(f"  {exercise}: {count}")

def main():
    tracker = HybridExerciseTracker()
    tracker.run_hybrid_tracking()

if __name__ == "__main__":
    main()