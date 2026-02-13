"""
Utility functions for processing exercise tracking data
"""
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler, MinMaxScaler
import cv2
import mediapipe as mp

class DataProcessor:
    def __init__(self):
        self.scaler = StandardScaler()
        # Try to initialize MediaPipe pose detector
        self.pose_detector = None
        self._initialize_pose_detector()
        
    def _initialize_pose_detector(self):
        """Initialize MediaPipe pose detector with fallback options"""
        try:
            # Try the legacy solutions API first (more stable)
            self.pose_detector = mp.solutions.pose.Pose(
                static_image_mode=True,
                model_complexity=1,
                enable_segmentation=False,
                min_detection_confidence=0.5
            )
            print("MediaPipe pose detector initialized successfully")
        except Exception as e:
            print(f"Could not initialize MediaPipe pose detector: {e}")
            print("Falling back to basic feature extraction")
            self.pose_detector = None
        
    def extract_pose_features(self, image):
        """
        Extract pose features from an image using MediaPipe or basic image features
        """
        # Try MediaPipe first if available
        if self.pose_detector is not None:
            try:
                # Convert BGR to RGB
                rgb_image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
                
                # Process the image with MediaPipe
                results = self.pose_detector.process(rgb_image)
                
                if results.pose_landmarks:
                    # Extract key pose landmarks (features)
                    landmarks = []
                    # Take all 33 pose landmarks
                    for landmark in results.pose_landmarks.landmark:
                        landmarks.extend([landmark.x, landmark.y, landmark.z, landmark.visibility])
                        
                    return np.array(landmarks)
            except Exception as e:
                print(f"Warning: Error extracting pose features with MediaPipe: {e}")
                # Fall back to basic features
                pass
        
        # Fallback: Extract basic image features
        return self._extract_basic_features(image)
    
    def _extract_basic_features(self, image):
        """
        Extract basic features from image when MediaPipe is not available
        The model expects 10 features to match the original training input
        """
        try:
            # Convert to grayscale
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
            
            # Resize to fixed size
            resized = cv2.resize(gray, (32, 32))  # Smaller size for fewer features
            
            # Extract basic statistical features (aiming for 10 features total)
            features = [
                np.mean(resized),      # Average intensity
                np.std(resized),       # Intensity variation
                np.min(resized),       # Minimum intensity
                np.max(resized),       # Maximum intensity
                np.median(resized),    # Median intensity
                np.var(resized),       # Variance
                np.percentile(resized, 25),  # 1st quartile
                np.percentile(resized, 75),  # 3rd quartile
                np.sum(resized > np.mean(resized)),  # Number of pixels above mean
                np.sum(resized < np.mean(resized))   # Number of pixels below mean
            ]
            
            # Ensure we have exactly 10 features
            features = np.array(features[:10])
            if len(features) < 10:
                # Pad with zeros if we have fewer than 10
                features = np.pad(features, (0, 10 - len(features)), 'constant')
            
            return features.astype(np.float32)
        except Exception as e:
            print(f"Error extracting basic features: {e}")
            # Return zeros as fallback with correct shape
            return np.zeros(10, dtype=np.float32)
    
    def extract_temporal_features(self, pose_sequence):
        """
        Extract temporal features from a sequence of poses
        """
        if len(pose_sequence) < 2:
            return None
            
        # Calculate velocities and accelerations
        velocities = []
        accelerations = []
        
        for i in range(1, len(pose_sequence)):
            vel = pose_sequence[i] - pose_sequence[i-1]
            velocities.append(vel)
            
        for i in range(1, len(velocities)):
            acc = velocities[i] - velocities[i-1]
            accelerations.append(acc)
        
        # Return statistical features
        if velocities:
            vel_mean = np.mean(velocities, axis=0)
            vel_std = np.std(velocities, axis=0)
        else:
            vel_mean = np.zeros(len(pose_sequence[0]))
            vel_std = np.zeros(len(pose_sequence[0]))
            
        if accelerations:
            acc_mean = np.mean(accelerations, axis=0)
            acc_std = np.std(accelerations, axis=0)
        else:
            acc_mean = np.zeros(len(pose_sequence[0]))
            acc_std = np.zeros(len(pose_sequence[0]))
        
        return np.concatenate([vel_mean, vel_std, acc_mean, acc_std])
    
    def normalize_features(self, features):
        """
        Normalize features using StandardScaler
        """
        if features.ndim == 1:
            features = features.reshape(1, -1)
        
        normalized = self.scaler.fit_transform(features)
        return normalized
    
    def detect_exercise_phase(self, pose_landmarks, exercise_type='pushup'):
        """
        Detect the phase of an exercise (e.g., up/down for push-ups)
        """
        if exercise_type.lower() == 'pushup':
            return self._detect_pushup_phase(pose_landmarks)
        elif exercise_type.lower() == 'situp':
            return self._detect_situp_phase(pose_landmarks)
        elif exercise_type.lower() == 'squat':
            return self._detect_squat_phase(pose_landmarks)
        else:
            return 'unknown'
    
    def _detect_pushup_phase(self, landmarks):
        """
        Detect if the person is in up or down phase of a push-up
        """
        # landmarks array contains [x1,y1,z1,v1,x2,y2,z2,v2,...] for 33 landmarks
        if len(landmarks) < 132:  # 33 landmarks * 4 values each
            return 'unknown'
            
        # Extract key landmark coordinates (using approximate indices)
        # Nose (index 0): x,y,z,visibility at positions 0,1,2,3
        nose_y = landmarks[1]
        
        # Left wrist (index 15): at positions 60,61,62,63
        left_wrist_y = landmarks[61]
        
        # Right wrist (index 16): at positions 64,65,66,67
        right_wrist_y = landmarks[65]
        
        # Left shoulder (index 11): at positions 44,45,46,47
        left_shoulder_y = landmarks[45]
        
        # Right shoulder (index 12): at positions 48,49,50,51
        right_shoulder_y = landmarks[49]
        
        # Calculate distance from nose to average wrist position
        avg_wrist_y = (left_wrist_y + right_wrist_y) / 2
        nose_to_wrist_dist = abs(nose_y - avg_wrist_y)
        
        # Calculate shoulder height relative to wrists
        avg_shoulder_y = (left_shoulder_y + right_shoulder_y) / 2
        shoulder_wrist_diff = avg_shoulder_y - avg_wrist_y
        
        # Determine phase based on these metrics
        if shoulder_wrist_diff < 0.1 and nose_to_wrist_dist < 0.3:  # Close to ground
            return 'down'
        elif shoulder_wrist_diff > 0.2 and nose_to_wrist_dist > 0.4:  # Away from ground
            return 'up'
        else:
            return 'transition'
    
    def _detect_situp_phase(self, landmarks):
        """
        Detect if the person is in up or down phase of a sit-up
        """
        # landmarks array contains [x1,y1,z1,v1,x2,y2,z2,v2,...] for 33 landmarks
        if len(landmarks) < 132:  # 33 landmarks * 4 values each
            return 'unknown'
            
        # Extract key landmark coordinates
        # Nose (index 0): x,y,z,visibility at positions 0,1,2,3
        nose_y = landmarks[1]
        
        # Left hip (index 23): at positions 92,93,94,95
        left_hip_y = landmarks[93]
        
        # Right hip (index 24): at positions 96,97,98,99
        right_hip_y = landmarks[97]
        
        # Left knee (index 25): at positions 100,101,102,103
        left_knee_y = landmarks[101]
        
        # Right knee (index 26): at positions 104,105,106,107
        right_knee_y = landmarks[105]
        
        # Calculate hip-nose vertical distance (indicating how upright the person is)
        avg_hip_y = (left_hip_y + right_hip_y) / 2
        nose_hip_vertical_dist = abs(nose_y - avg_hip_y)
        
        # Calculate spine angle approximation
        spine_angle = abs(left_hip_y - nose_y)
        
        if nose_hip_vertical_dist < 0.3 or spine_angle > 0.5:  # Lying down
            return 'down'
        elif nose_hip_vertical_dist > 0.5 and spine_angle < 0.3:  # Sitting up straight
            return 'up'
        else:
            return 'transition'
    
    def _detect_squat_phase(self, landmarks):
        """
        Detect if the person is in up or down phase of a squat
        """
        # landmarks array contains [x1,y1,z1,v1,x2,y2,z2,v2,...] for 33 landmarks
        if len(landmarks) < 132:  # 33 landmarks * 4 values each
            return 'unknown'
            
        # Extract key landmark coordinates
        # Nose (index 0): x,y,z,visibility at positions 0,1,2,3
        nose_y = landmarks[1]
        
        # Left hip (index 23): at positions 92,93,94,95
        left_hip_y = landmarks[93]
        
        # Right hip (index 24): at positions 96,97,98,99
        right_hip_y = landmarks[97]
        
        # Left knee (index 25): at positions 100,101,102,103
        left_knee_y = landmarks[101]
        
        # Right knee (index 26): at positions 104,105,106,107
        right_knee_y = landmarks[105]
        
        # Left ankle (index 27): at positions 108,109,110,111
        left_ankle_y = landmarks[109]
        
        # Right ankle (index 28): at positions 112,113,114,115
        right_ankle_y = landmarks[113]
        
        # Calculate hip height relative to feet
        avg_hip_y = (left_hip_y + right_hip_y) / 2
        avg_ankle_y = (left_ankle_y + right_ankle_y) / 2
        hip_height = abs(avg_hip_y - avg_ankle_y)
        
        # Calculate knee bend angle approximation
        avg_knee_y = (left_knee_y + right_knee_y) / 2
        knee_hip_dist = abs(avg_knee_y - avg_hip_y)
        
        if hip_height < 0.3 or knee_hip_dist < 0.2:  # Low position
            return 'down'
        elif hip_height > 0.5 or knee_hip_dist > 0.4:  # High position
            return 'up'
        else:
            return 'transition'

def smooth_predictions(predictions, window_size=3):
    """
    Smooth predictions using a sliding window
    """
    if len(predictions) < window_size:
        return predictions
        
    smoothed = []
    for i in range(len(predictions)):
        start_idx = max(0, i - window_size // 2)
        end_idx = min(len(predictions), i + window_size // 2 + 1)
        window = predictions[start_idx:end_idx]
        
        # Count occurrences of each prediction in the window
        counts = {}
        for pred in window:
            counts[pred] = counts.get(pred, 0) + 1
        
        # Use the most common prediction in the window
        most_common = max(counts, key=counts.get)
        smoothed.append(most_common)
    
    return smoothed