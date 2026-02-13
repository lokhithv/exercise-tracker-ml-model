"""
Exercise Tracking ML Model
This script implements a machine learning model to track individual exercise counts like push-ups.
"""

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
import cv2
import os
import json

class ExerciseTrackerML:
    def __init__(self):
        self.model = None
        self.exercise_types = ['push-up', 'sit-up', 'squat', 'jumping-jack']
        
    def load_data(self, data_path):
        """
        Load exercise data from various sources
        For now, we'll simulate data loading
        """
        # In a real implementation, this would load actual sensor/video data
        print(f"Loading data from {data_path}")
        return self.generate_sample_data()
    
    def generate_sample_data(self):
        """
        Generate sample exercise data for demonstration purposes
        """
        # Simulate features for exercise tracking (could be from video analysis, IMU sensors, etc.)
        np.random.seed(42)
        n_samples = 1000
        
        # Features could represent body joint angles, movement velocity, acceleration, etc.
        features = np.random.randn(n_samples, 10)
        
        # Labels: 0=push-up, 1=sit-up, 2=squat, 3=jumping-jack, 4=no-exercise
        labels = np.random.randint(0, 5, size=n_samples)
        
        # Add some realistic patterns to the data
        for i in range(n_samples):
            exercise_type = labels[i]
            if exercise_type == 0:  # push-up
                # Push-ups typically involve arm movements
                features[i, 0] += 1.5  # shoulder movement
                features[i, 1] += 1.2  # elbow movement
            elif exercise_type == 1:  # sit-up
                # Sit-ups involve core movement
                features[i, 2] += 1.8  # hip movement
                features[i, 3] += 1.0  # knee movement
            elif exercise_type == 2:  # squat
                # Squats involve leg movement
                features[i, 4] += 1.6  # hip movement
                features[i, 5] += 1.4  # knee movement
                features[i, 6] += 1.2  # ankle movement
            elif exercise_type == 3:  # jumping-jack
                # Jumping jacks involve full body movement
                features[i, 0] += 1.0  # shoulder
                features[i, 4] += 1.0  # hip
                features[i, 7] += 1.5  # arm spread
            # No exercise (4) remains unchanged
        
        return features, labels
    
    def preprocess_data(self, features, labels=None):
        """
        Preprocess the exercise data
        """
        # Normalize features
        from sklearn.preprocessing import StandardScaler
        scaler = StandardScaler()
        features_scaled = scaler.fit_transform(features)
        
        return features_scaled, labels
    
    def train_model(self, features, labels):
        """
        Train the exercise classification model
        """
        # Split the data
        X_train, X_test, y_train, y_test = train_test_split(
            features, labels, test_size=0.2, random_state=42
        )
        
        # Initialize and train the model
        self.model = RandomForestClassifier(n_estimators=100, random_state=42)
        self.model.fit(X_train, y_train)
        
        # Evaluate the model
        y_pred = self.model.predict(X_test)
        accuracy = accuracy_score(y_test, y_pred)
        
        print(f"Model trained with accuracy: {accuracy:.2f}")
        
        return accuracy
    
    def predict_exercise(self, features):
        """
        Predict the exercise type from features
        """
        if self.model is None:
            raise ValueError("Model not trained yet!")
            
        predictions = self.model.predict(features)
        probabilities = self.model.predict_proba(features) if hasattr(self.model, "predict_proba") else None
        
        results = []
        for i, pred in enumerate(predictions):
            exercise_name = self.exercise_types[pred] if pred < len(self.exercise_types) else "unknown"
            prob = max(probabilities[i]) if probabilities is not None else None
            results.append({
                "exercise": exercise_name,
                "prediction_id": int(pred),
                "confidence": float(prob) if prob is not None else None
            })
        
        return results
    
    def count_repetitions(self, exercise_sequence):
        """
        Count repetitions of a specific exercise
        This is a simplified version - in reality, this would analyze temporal patterns
        """
        if not exercise_sequence:
            return 0
            
        # Identify transitions from no-exercise to exercise
        rep_count = 0
        in_exercise = False
        
        for item in exercise_sequence:
            exercise_type = item.get('exercise', 'unknown')
            confidence = item.get('confidence', 0)
            
            # Consider it a valid exercise if confidence is high enough
            if exercise_type != 'unknown' and confidence > 0.7:
                if not in_exercise:
                    # Start of a new repetition
                    rep_count += 1
                    in_exercise = True
            else:
                in_exercise = False
        
        return rep_count

def main():
    print("Initializing Exercise Tracker ML Model...")
    
    # Initialize the tracker
    tracker = ExerciseTrackerML()
    
    # Load and prepare data
    print("Loading data...")
    features, labels = tracker.load_data("./data/")
    
    # Preprocess data
    print("Preprocessing data...")
    features_processed, labels_processed = tracker.preprocess_data(features, labels)
    
    # Train the model
    print("Training model...")
    accuracy = tracker.train_model(features_processed, labels_processed)
    
    # Simulate predicting exercises for a sequence
    print("\nSimulating exercise tracking...")
    
    # Generate a sequence of exercise movements
    test_features = features_processed[:50]  # Take first 50 samples
    predictions = tracker.predict_exercise(test_features)
    
    # Count repetitions
    rep_count = tracker.count_repetitions(predictions)
    
    print(f"\nPredicted exercises in sequence:")
    for i, pred in enumerate(predictions[:10]):  # Show first 10 predictions
        print(f"  {i+1}: {pred['exercise']} (confidence: {pred['confidence']:.2f})")
    
    print(f"\nTotal repetitions counted: {rep_count}")
    
    print("\nExercise tracking model ready!")

if __name__ == "__main__":
    main()