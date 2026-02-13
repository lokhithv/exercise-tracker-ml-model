"""
Simple Exercise Tracker - Clean, focused implementation
Based on the working system but simplified for clarity
"""
import cv2
import numpy as np
import time
import mediapipe as mp

class SimpleExerciseTracker:
    def __init__(self):
        # Initialize with fallback approach like the working system
        self.initialize_pose_detector()
        
        # Simple tracking state
        self.exercise_counts = {
            'pushups': 0,
            'squats': 0, 
            'situps': 0,
            'jumping_jacks': 0
        }
        
        self.current_exercise = None
        self.arm_angles = []
        self.leg_angles = []
        self.last_detection_time = time.time()
        
    def initialize_pose_detector(self):
        """Initialize MediaPipe with fallback, same as working system."""
        try:
            # Try the legacy solutions API first (more stable)
            self.pose_detector = mp.solutions.pose.Pose(
                static_image_mode=False,
                model_complexity=1,
                enable_segmentation=False,
                min_detection_confidence=0.5,
                min_tracking_confidence=0.5
            )
            print("MediaPipe pose detector initialized successfully")
        except Exception as e:
            print(f"Could not initialize MediaPipe pose detector: {e}")
            print("Falling back to basic tracking")
            self.pose_detector = None
    
    def calculate_angle(self, p1, p2, p3):
        """Calculate angle between three points."""
        try:
            # Convert normalized coordinates to angles
            angle = np.arctan2(p3.y - p2.y, p3.x - p2.x) - np.arctan2(p1.y - p2.y, p1.x - p2.x)
            angle = np.abs(angle * 180.0 / np.pi)
            if angle > 180:
                angle = 360 - angle
            return angle
        except:
            return None
    
    def detect_exercise_from_pose(self, landmarks):
        """Simple exercise detection from pose landmarks."""
        if not landmarks:
            return None, {}
        
        try:
            # Get key landmarks (using standard MediaPipe indices)
            # Left side: shoulder(11), elbow(13), wrist(15), hip(23), knee(25), ankle(27)
            # Right side: shoulder(12), elbow(14), wrist(16), hip(24), knee(26), ankle(28)
            
            # Push-up detection - arm angles
            left_shoulder = landmarks[11]
            left_elbow = landmarks[13] 
            left_wrist = landmarks[15]
            
            right_shoulder = landmarks[12]
            right_elbow = landmarks[14]
            right_wrist = landmarks[16]
            
            left_arm_angle = self.calculate_angle(left_shoulder, left_elbow, left_wrist)
            right_arm_angle = self.calculate_angle(right_shoulder, right_elbow, right_wrist)
            
            if left_arm_angle is not None and right_arm_angle is not None:
                avg_arm_angle = (left_arm_angle + right_arm_angle) / 2
                
                # ULTRA-FLEXIBLE push-up detection - any arm bend counts
                if avg_arm_angle < 160:  # Very generous - arms not fully straight
                    return 'pushups', {'phase': 'down', 'confidence': 0.9, 'raw_angle': avg_arm_angle}
                else:  # Arms relatively straight (even slightly bent is OK)
                    return 'pushups', {'phase': 'up', 'confidence': 0.9, 'raw_angle': avg_arm_angle}
            
            # Squat detection - leg angles
            left_hip = landmarks[23]
            left_knee = landmarks[25]
            left_ankle = landmarks[27]
            
            right_hip = landmarks[24]
            right_knee = landmarks[26]
            right_ankle = landmarks[28]
            
            left_leg_angle = self.calculate_angle(left_hip, left_knee, left_ankle)
            right_leg_angle = self.calculate_angle(right_hip, right_knee, right_ankle)
            
            if left_leg_angle is not None and right_leg_angle is not None:
                avg_leg_angle = (left_leg_angle + right_leg_angle) / 2
                
                # More flexible thresholds for squats - tolerate partial squats
                if avg_leg_angle < 140:  # Knees bent/moderately flexed (more flexible)
                    return 'squats', {'phase': 'down', 'confidence': 0.8, 'raw_angle': avg_leg_angle}
                elif avg_leg_angle > 150:  # Legs relatively straight (more flexible)
                    return 'squats', {'phase': 'up', 'confidence': 0.8, 'raw_angle': avg_leg_angle}
                    
        except (IndexError, AttributeError, TypeError):
            pass
        
        # Fallback detection methods for imperfect movements
        try:
            # Wrist position detection for push-ups (PRIMARY backup method)
            left_wrist = landmarks[15]
            left_shoulder = landmarks[11]
            right_wrist = landmarks[16]
            right_shoulder = landmarks[12]
            
            # If wrists are below shoulder level, likely push-up down phase
            left_wrist_below_shoulder = left_wrist.y > left_shoulder.y + 0.01  # Very sensitive
            right_wrist_below_shoulder = right_wrist.y > right_shoulder.y + 0.01
            
            if left_wrist_below_shoulder and right_wrist_below_shoulder:
                return 'pushups', {'phase': 'down', 'confidence': 0.85, 'method': 'wrist_position'}
            elif not left_wrist_below_shoulder or not right_wrist_below_shoulder:
                return 'pushups', {'phase': 'up', 'confidence': 0.85, 'method': 'wrist_position'}
                
            # Height-based detection - hips relative to head (for squats)
            nose = landmarks[0]
            left_hip = landmarks[23]
            right_hip = landmarks[24]
            avg_hip_height = (left_hip.y + right_hip.y) / 2
            
            # If hips are significantly lower than nose, likely squatting
            height_diff = avg_hip_height - nose.y
            if height_diff > 0.03:  # More sensitive for squats
                return 'squats', {'phase': 'down', 'confidence': 0.7, 'method': 'height_based'}
            elif height_diff < 0.01:  # Hips at/near normal height
                return 'squats', {'phase': 'up', 'confidence': 0.7, 'method': 'height_based'}
                
            # Wrist position detection for push-ups
            left_wrist = landmarks[15]
            left_elbow = landmarks[13]
            right_wrist = landmarks[16]
            right_elbow = landmarks[14]
            
            # If wrists are below elbows, likely push-up down phase
            left_wrist_low = left_wrist.y > left_elbow.y + 0.03
            right_wrist_low = right_wrist.y > right_elbow.y + 0.03
            
            if left_wrist_low and right_wrist_low:
                return 'pushups', {'phase': 'down', 'confidence': 0.6, 'method': 'wrist_position'}
            elif not left_wrist_low and not right_wrist_low:
                return 'pushups', {'phase': 'up', 'confidence': 0.6, 'method': 'wrist_position'}
                
        except (IndexError, AttributeError, TypeError):
            pass
        
        return None, {}
    
    def update_repetition_count(self, exercise, phase_info):
        """Simple repetition counting logic."""
        if not exercise or not phase_info:
            return False
            
        current_phase = phase_info.get('phase')
        if current_phase not in ['up', 'down']:
            return False
        
        # Store phase history for this exercise
        if not hasattr(self, 'phase_history'):
            self.phase_history = {}
        
        if exercise not in self.phase_history:
            self.phase_history[exercise] = {'current': None, 'previous': None, 'last_change': 0}
        
        current_time = time.time()
        last_change = self.phase_history[exercise]['last_change']
        
        # More flexible debounce - allow quicker transitions for imperfect movements
        if current_time - last_change < 0.5:  # Reduced from 0.8 to 0.5 seconds
            return False
        
        previous_phase = self.phase_history[exercise]['previous']
        current_stored_phase = self.phase_history[exercise]['current']
        
        # Update phase tracking
        if current_phase != current_stored_phase:
            self.phase_history[exercise]['previous'] = current_stored_phase
            self.phase_history[exercise]['current'] = current_phase
            self.phase_history[exercise]['last_change'] = current_time
            
            # Count repetition: down → up transition
            if (previous_phase == 'down' and current_phase == 'up' and 
                current_stored_phase == 'up'):
                if exercise in self.exercise_counts:
                    self.exercise_counts[exercise] += 1
                    return True
        
        return False
    
    def run(self):
        """Main tracking loop."""
        print("Starting Simple Exercise Tracker...")
        print("Press 'q' to quit")
        print("Supports: Push-ups, Squats")
        
        cap = cv2.VideoCapture(0)
        if not cap.isOpened():
            print("Error: Could not open webcam")
            return
        
        frame_count = 0
        last_rep_time = time.time()
        
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            
            frame_count += 1
            
            # Mirror the frame
            frame = cv2.flip(frame, 1)
            
            # Process pose
            detected_exercise = None
            phase_info = {}
            
            if self.pose_detector:
                try:
                    # Convert BGR to RGB for MediaPipe
                    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                    results = self.pose_detector.process(rgb_frame)
                    
                    # Draw landmarks if detected
                    if results.pose_landmarks:
                        mp.solutions.drawing_utils.draw_landmarks(
                            frame,
                            results.pose_landmarks,
                            mp.solutions.pose.POSE_CONNECTIONS,
                            mp.solutions.drawing_utils.DrawingSpec(color=(0, 255, 0), thickness=2, circle_radius=2),
                            mp.solutions.drawing_utils.DrawingSpec(color=(0, 0, 255), thickness=2, circle_radius=2)
                        )
                        
                        # Detect exercise
                        detected_exercise, phase_info = self.detect_exercise_from_pose(
                            results.pose_landmarks.landmark
                        )
                        
                except Exception as e:
                    print(f"Pose detection error: {e}")
            
            # Update repetition counting - ULTRA lenient for any movement
            new_rep = False
            if detected_exercise and phase_info.get('confidence', 0) > 0.3:  # Very low threshold to catch everything
                new_rep = self.update_repetition_count(detected_exercise, phase_info)
                self.current_exercise = detected_exercise
                self.last_detection_time = time.time()
            
            # Auto-reset if no detection for a while
            if time.time() - self.last_detection_time > 2.0:
                self.current_exercise = None
            
            # Display information with debug
            detection_method = phase_info.get('method', 'angle_based') if phase_info else 'none'
            cv2.putText(frame, f"Current: {self.current_exercise or 'None'} ({detection_method})", 
                       (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            
            # Display counts
            y_offset = 60
            for exercise, count in self.exercise_counts.items():
                color = (0, 255, 255) if exercise == self.current_exercise else (200, 200, 200)
                cv2.putText(frame, f"{exercise}: {count}", (10, y_offset), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
                y_offset += 25
            
            # Show NEW REP notification
            if new_rep and time.time() - last_rep_time < 1.0:
                cv2.putText(frame, "NEW REP!", (frame.shape[1]//2-80, frame.shape[0]//2),
                           cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 0, 255), 3)
            elif new_rep:
                last_rep_time = time.time()
            
            # Instructions
            cv2.putText(frame, "Perform clear up/down movements", 
                       (10, frame.shape[0]-20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
            
            # Show frame
            cv2.imshow('Simple Exercise Tracker', frame)
            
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
    tracker = SimpleExerciseTracker()
    tracker.run()

if __name__ == "__main__":
    main()