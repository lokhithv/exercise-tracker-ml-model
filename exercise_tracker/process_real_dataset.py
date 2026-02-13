"""
Script to process real exercise videos for training the exercise recognition model
This script assumes you have the exercise dataset with labeled exercise videos
"""
import os
import cv2
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import mediapipe as mp
from models.exercise_classifier import ExerciseClassifier
from utils.data_processor import DataProcessor
import tensorflow as tf

class ExerciseDatasetProcessor:
    def __init__(self):
        self.processor = DataProcessor()
        # Define exercise classes based on the dataset
        self.exercise_classes = {
            'push_up': 0,
            'pull_up': 1,
            'squat': 2,
            'sit_up': 3,
            'jumping_jacks': 4,
            'lunges': 5,
            'plank': 6
        }
        self.reverse_classes = {v: k for k, v in self.exercise_classes.items()}
        
    def extract_features_from_video(self, video_path, max_frames=30):
        """
        Extract pose features from a video file
        """
        cap = cv2.VideoCapture(video_path)
        features_list = []
        
        frame_count = 0
        while True:
            ret, frame = cap.read()
            if not ret or frame_count >= max_frames:
                break
                
            # Extract pose features from frame
            features = self.processor.extract_pose_features(frame)
            if features is not None:
                features_list.append(features)
            
            frame_count += 1
        
        cap.release()
        
        if len(features_list) == 0:
            return None
            
        # Convert to numpy array and pad/truncate to fixed length
        features_array = np.array(features_list)
        if len(features_array) < max_frames:
            # Pad with zeros if video is shorter than max_frames
            padding = np.zeros((max_frames - len(features_array), features_array.shape[1]))
            features_array = np.vstack([features_array, padding])
        else:
            # Truncate if video is longer than max_frames
            features_array = features_array[:max_frames]
        
        return features_array
    
    def load_dataset(self, dataset_path):
        """
        Load exercise dataset from directory structure
        Expected structure:
        dataset_path/
          ├── push_up/
          ├── pull_up/
          ├── squat/
          ├── sit_up/
          ├── jumping_jacks/
          └── lunges/
        """
        X = []
        y = []
        
        print("Loading dataset...")
        for exercise_name, class_idx in self.exercise_classes.items():
            exercise_dir = os.path.join(dataset_path, exercise_name)
            if not os.path.exists(exercise_dir):
                print(f"Warning: Directory {exercise_dir} does not exist, skipping...")
                continue
                
            video_files = [f for f in os.listdir(exercise_dir) 
                          if f.lower().endswith(('.mp4', '.avi', '.mov', '.mkv', '.wmv'))]
            
            print(f"Processing {len(video_files)} videos for {exercise_name}")
            
            for i, video_file in enumerate(video_files):
                video_path = os.path.join(exercise_dir, video_file)
                
                print(f"  Processing {video_file} ({i+1}/{len(video_files)})")
                features = self.extract_features_from_video(video_path)
                
                if features is not None:
                    X.append(features)
                    y.append(class_idx)
                else:
                    print(f"    Warning: Could not extract features from {video_file}")
        
        if len(X) == 0:
            print("No valid videos found in dataset!")
            return None, None
        
        X = np.array(X)
        y = np.array(y)
        
        print(f"Dataset loaded: {X.shape}, labels: {y.shape}")
        return X, y
    
    def train_model_with_real_data(self, dataset_path, epochs=50):
        """
        Train the exercise recognition model with real dataset
        """
        # Load the dataset
        X, y = self.load_dataset(dataset_path)
        
        if X is None or y is None:
            print("Failed to load dataset, using synthetic data for demonstration")
            # Generate synthetic data for demo purposes
            from utils.data_generator import ExerciseDataGenerator
            generator = ExerciseDataGenerator()
            X_synthetic, y_synthetic = generator.generate_data(1000, sequence_length=30)
            X, y = X_synthetic, y_synthetic
        
        # Split the data
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
        X_train, X_val, y_train, y_val = train_test_split(X_train, y_train, test_size=0.2, random_state=42)
        
        print(f"Training set: {X_train.shape}, Validation set: {X_val.shape}, Test set: {X_test.shape}")
        
        # Initialize and train the classifier
        classifier = ExerciseClassifier(input_shape=(X_train.shape[1], X_train.shape[2]), num_classes=len(self.exercise_classes))
        
        print("Training the model...")
        history = classifier.train(X_train, y_train, X_val, y_val, epochs=epochs, batch_size=16)
        
        # Evaluate the model
        print("Evaluating the model...")
        test_loss, test_accuracy = classifier.evaluate(X_test, y_test)
        print(f"Test Accuracy: {test_accuracy:.4f}")
        
        # Save the trained model
        classifier.model.save("real_exercise_tracking_model.h5")
        print("Model saved as 'real_exercise_tracking_model.h5'")
        
        return classifier, history

def main():
    processor = ExerciseDatasetProcessor()
    
    # Path to the downloaded dataset
    dataset_path = "./exercise_dataset"  # Update this to your actual dataset path
    
    # Check if dataset exists, if not use synthetic data
    if not os.path.exists(dataset_path):
        print(f"Dataset path {dataset_path} does not exist.")
        print("Please download the dataset first or create the directory structure manually.")
        print("Expected structure:")
        for exercise in processor.exercise_classes.keys():
            print(f"  {dataset_path}/{exercise}/")
        return
    
    # Train the model with real data
    classifier, history = processor.train_model_with_real_data(dataset_path, epochs=30)
    
    print("Training completed successfully!")

if __name__ == "__main__":
    main()