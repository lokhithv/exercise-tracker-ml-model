"""
Script to train the exercise recognition model using the real dataset from Kaggle
"""
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from models.exercise_classifier import ExerciseClassifier
import tensorflow as tf
import os

def load_and_prepare_real_dataset():
    """
    Load and prepare the real exercise dataset from Kaggle
    """
    print("Loading real exercise dataset...")
    
    # Load the CSV files from the downloaded dataset
    try:
        # Load landmarks data (key pose coordinates)
        landmarks_df = pd.read_csv('exercise_dataset/landmarks.csv')
        print(f"Loaded landmarks data with shape: {landmarks_df.shape}")
        
        # Load labels data
        labels_df = pd.read_csv('exercise_dataset/labels.csv')
        print(f"Loaded labels data with shape: {labels_df.shape}")
        
        # Combine the data
        # The landmarks.csv contains the pose landmark coordinates
        # The labels.csv contains the exercise labels
        
        # Extract features (landmark coordinates) and labels
        # Skip the first column if it's an index
        if 'Unnamed: 0' in landmarks_df.columns:
            X = landmarks_df.drop(['Unnamed: 0'], axis=1).values
        else:
            X = landmarks_df.values
        
        # If labels_df has an index column, drop it
        if 'Unnamed: 0' in labels_df.columns:
            y_raw = labels_df.drop(['Unnamed: 0'], axis=1)
        else:
            y_raw = labels_df
        
        # Get the label column (assuming it's the first column after index)
        if len(y_raw.columns) > 0:
            y = y_raw.iloc[:, 0].values  # Get the first column which should be the labels
        else:
            # If there's only one column in labels_df, use it directly
            y = labels_df.values.ravel()
        
        print(f"Features shape: {X.shape}")
        print(f"Labels shape: {y.shape}")
        print(f"Unique labels: {np.unique(y)}")
        
        # Encode the labels to numeric values
        label_encoder = LabelEncoder()
        y_encoded = label_encoder.fit_transform(y)
        
        print(f"Encoded labels shape: {y_encoded.shape}")
        print(f"Label classes: {label_encoder.classes_}")
        print(f"Encoded label values: {np.unique(y_encoded)}")
        
        return X, y_encoded, label_encoder
        
    except FileNotFoundError as e:
        print(f"Dataset files not found: {e}")
        print("Make sure you have downloaded the dataset first.")
        return None, None, None
    except Exception as e:
        print(f"Error loading dataset: {e}")
        return None, None, None

def train_model_with_real_data():
    """
    Train the exercise recognition model with the real dataset
    """
    # Load the real dataset
    X, y, label_encoder = load_and_prepare_real_dataset()
    
    if X is None or y is None:
        print("Failed to load dataset. Exiting.")
        return
    
    # Split the data
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    X_train, X_val, y_train, y_val = train_test_split(X_train, y_train, test_size=0.2, random_state=42, stratify=y_train)
    
    print(f"Training set: {X_train.shape}, labels: {y_train.shape}")
    print(f"Validation set: {X_val.shape}, labels: {y_val.shape}")
    print(f"Test set: {X_test.shape}, labels: {y_test.shape}")
    
    # Normalize the features
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_val_scaled = scaler.transform(X_val)
    X_test_scaled = scaler.transform(X_test)
    
    # Adjust input shape for the model
    input_shape = (X_train_scaled.shape[1],)  # Number of features
    num_classes = len(np.unique(y))
    
    print(f"Input shape: {input_shape}")
    print(f"Number of classes: {num_classes}")
    
    # Initialize and train the classifier
    classifier = ExerciseClassifier(input_shape=input_shape, num_classes=num_classes)
    
    print("Training the model with real dataset...")
    history = classifier.train(
        X_train_scaled, y_train, 
        X_val_scaled, y_val, 
        epochs=50, 
        batch_size=32
    )
    
    # Evaluate the model
    print("Evaluating the model...")
    test_loss, test_accuracy = classifier.evaluate(X_test_scaled, y_test)
    print(f"Test Accuracy: {test_accuracy:.4f}")
    
    # Save the trained model, scaler, and label encoder
    classifier.model.save("real_exercise_tracking_model.h5")
    print("Model saved as 'real_exercise_tracking_model.h5'")
    
    # Save the scaler
    import joblib
    joblib.dump(scaler, 'scaler.pkl')
    joblib.dump(label_encoder, 'label_encoder.pkl')
    print("Scaler and label encoder saved.")
    
    return classifier, history, scaler, label_encoder

def main():
    print("Training exercise recognition model with real dataset from Kaggle")
    print("="*60)
    
    classifier, history, scaler, label_encoder = train_model_with_real_data()
    
    print("\nTraining completed successfully!")
    print("Model saved as 'real_exercise_tracking_model.h5'")
    print("You can now use this model for real-time exercise tracking.")

if __name__ == "__main__":
    main()