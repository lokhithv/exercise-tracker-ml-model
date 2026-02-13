"""
Data generation and preprocessing utilities for exercise tracking
"""
import numpy as np
import pandas as pd
import cv2
import os
from typing import Tuple, List, Dict
import mediapipe as mp
from sklearn.preprocessing import StandardScaler, MinMaxScaler
from utils.data_processor import DataProcessor

class ExerciseDataGenerator:
    def __init__(self):
        self.processor = DataProcessor()
        self.scaler = StandardScaler()
        self.label_map = {
            'push-up': 0,
            'sit-up': 1, 
            'squat': 2,
            'jumping-jack': 3,
            'no-exercise': 4
        }
        self.reverse_label_map = {v: k for k, v in self.label_map.items()}
        
    def generate_synthetic_video_data(self, num_samples=1000, sequence_length=10) -> Tuple[np.ndarray, np.ndarray]:
        """
        Generate synthetic video-based exercise data
        Each sample is a sequence of pose features over time
        """
        np.random.seed(42)
        
        # Features per frame: 33 landmarks * 4 (x, y, z, visibility) = 132 features
        # We'll use a subset for simplicity: 10 features per frame
        sequences = []
        labels = []
        
        for _ in range(num_samples):
            # Randomly select an exercise type
            exercise_type = np.random.choice(list(self.label_map.keys()))
            
            # Generate a sequence of poses for this exercise
            sequence = self._generate_exercise_sequence(exercise_type, sequence_length)
            sequences.append(sequence)
            labels.append(self.label_map[exercise_type])
        
        return np.array(sequences), np.array(labels)
    
    def _generate_exercise_sequence(self, exercise_type: str, sequence_length: int) -> np.ndarray:
        """
        Generate a sequence of poses for a specific exercise
        """
        sequence = []
        
        for frame_idx in range(sequence_length):
            # Base pose features (random noise)
            pose_features = np.random.normal(0, 0.1, size=10)
            
            # Add exercise-specific patterns
            if exercise_type == 'push-up':
                # Add push-up specific movement patterns
                t = frame_idx / sequence_length
                # Oscillating pattern for push-up motion
                pose_features[0] += 0.5 * np.sin(2 * np.pi * t * 2)  # Shoulder movement
                pose_features[1] += 0.4 * np.cos(2 * np.pi * t * 2)  # Elbow movement
                pose_features[2] += 0.3 * np.sin(2 * np.pi * t * 2 + np.pi/2)  # Core stability
                
            elif exercise_type == 'sit-up':
                # Add sit-up specific movement patterns
                t = frame_idx / sequence_length
                # Flexion/extension pattern
                pose_features[3] += 0.6 * np.sin(2 * np.pi * t * 1.5)  # Hip flexion
                pose_features[4] += 0.5 * np.cos(2 * np.pi * t * 1.5)  # Spine curvature
                pose_features[5] += 0.4 * np.sin(2 * np.pi * t * 1.5 + np.pi/3)  # Arm movement
                
            elif exercise_type == 'squat':
                # Add squat specific movement patterns
                t = frame_idx / sequence_length
                # Up/down pattern
                pose_features[6] += 0.7 * np.sin(np.pi * t * 2)  # Hip movement
                pose_features[7] += 0.6 * np.sin(np.pi * t * 2)  # Knee movement
                pose_features[8] += 0.5 * np.cos(np.pi * t * 2)  # Ankle movement
                
            elif exercise_type == 'jumping-jack':
                # Add jumping jack specific movement patterns
                t = frame_idx / sequence_length
                # Symmetrical arm/leg movement
                pose_features[0] += 0.5 * np.sin(2 * np.pi * t * 3)  # Arm spread
                pose_features[1] += 0.5 * np.sin(2 * np.pi * t * 3)  # Leg spread
                pose_features[2] += 0.4 * np.cos(2 * np.pi * t * 3)  # Core rotation
                
            elif exercise_type == 'no-exercise':
                # Minimal movement for no-exercise
                pose_features *= 0.3  # Reduce amplitude
                
            sequence.append(pose_features)
        
        return np.array(sequence)
    
    def preprocess_sequences(self, sequences: np.ndarray) -> np.ndarray:
        """
        Preprocess exercise sequences
        """
        # Reshape to flatten each sequence
        n_samples, seq_len, n_features = sequences.shape
        reshaped = sequences.reshape(n_samples, -1)
        
        # Normalize features
        normalized = self.scaler.fit_transform(reshaped)
        
        # Reshape back to sequence format
        processed = normalized.reshape(n_samples, seq_len, n_features)
        
        return processed
    
    def load_real_video_data(self, video_path: str) -> Tuple[np.ndarray, str]:
        """
        Load and process real video data
        This would extract pose features from actual exercise videos
        """
        cap = cv2.VideoCapture(video_path)
        pose_features = []
        
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break
                
            # Extract pose features from frame
            features = self.processor.extract_pose_features(frame)
            if features is not None:
                pose_features.append(features)
        
        cap.release()
        
        # Convert to numpy array
        pose_features = np.array(pose_features)
        
        # Extract exercise type from filename (assuming format: exercise_type_number.mp4)
        filename = os.path.basename(video_path)
        exercise_type = filename.split('_')[0]
        
        return pose_features, exercise_type
    
    def create_training_validation_split(self, X, y, val_ratio=0.2, test_ratio=0.1):
        """
        Create training, validation, and test splits
        """
        from sklearn.model_selection import train_test_split
        
        # First split: separate test set
        X_temp, X_test, y_temp, y_test = train_test_split(
            X, y, test_size=test_ratio, random_state=42, stratify=y
        )
        
        # Second split: separate train and validation sets
        val_ratio_adjusted = val_ratio / (1 - test_ratio)  # Adjust ratio for remaining data
        X_train, X_val, y_train, y_val = train_test_split(
            X_temp, y_temp, test_size=val_ratio_adjusted, random_state=42, stratify=y_temp
        )
        
        return X_train, X_val, X_test, y_train, y_val, y_test
    
    def augment_data(self, sequences: np.ndarray, labels: np.ndarray, augmentation_factor: int = 2):
        """
        Augment the training data to increase dataset size
        """
        augmented_sequences = [sequences]
        augmented_labels = [labels]
        
        for _ in range(augmentation_factor - 1):
            # Add noise to sequences
            noise = np.random.normal(0, 0.05, sequences.shape)
            noisy_sequences = sequences + noise
            
            augmented_sequences.append(noisy_sequences)
            augmented_labels.append(labels)
        
        return np.vstack(augmented_sequences), np.hstack(augmented_labels)

def create_feature_extractor():
    """
    Create a feature extractor for exercise tracking
    """
    model = tf.keras.Sequential([
        tf.keras.layers.Conv1D(32, kernel_size=3, activation='relu', input_shape=(None, 10)),
        tf.keras.layers.MaxPooling1D(pool_size=2),
        tf.keras.layers.Conv1D(64, kernel_size=3, activation='relu'),
        tf.keras.layers.GlobalAveragePooling1D(),
        tf.keras.layers.Dense(32, activation='relu')
    ])
    
    return model

if __name__ == "__main__":
    # Example usage
    generator = ExerciseDataGenerator()
    
    print("Generating synthetic exercise data...")
    sequences, labels = generator.generate_synthetic_video_data(num_samples=500, sequence_length=15)
    
    print(f"Generated {len(sequences)} sequences with shape {sequences.shape}")
    print(f"Label distribution: {np.bincount(labels)}")
    
    print("Preprocessing sequences...")
    processed_sequences = generator.preprocess_sequences(sequences)
    print(f"Processed sequences shape: {processed_sequences.shape}")
    
    print("Splitting data...")
    X_train, X_val, X_test, y_train, y_val, y_test = generator.create_training_validation_split(
        processed_sequences, labels
    )
    
    print(f"Train: {X_train.shape}, Val: {X_val.shape}, Test: {X_test.shape}")