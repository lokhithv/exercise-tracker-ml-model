"""
Simple script to evaluate the trained model and report accuracy
"""
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
import tensorflow as tf
from sklearn.metrics import accuracy_score, classification_report

def evaluate_model():
    print("Loading dataset...")
    # Load the real dataset
    landmarks_df = pd.read_csv('exercise_dataset/landmarks.csv')
    labels_df = pd.read_csv('exercise_dataset/labels.csv')
    merged_df = pd.merge(landmarks_df, labels_df, on='pose_id')

    # Extract features and labels
    feature_columns = [col for col in merged_df.columns if col not in ['pose_id', 'pose']]
    X = merged_df[feature_columns].values
    y = merged_df['pose'].values

    # Encode labels
    label_encoder = LabelEncoder()
    y_encoded = label_encoder.fit_transform(y)

    # Split data
    X_train, X_test, y_train, y_test = train_test_split(X, y_encoded, test_size=0.2, random_state=42)

    print(f"Dataset loaded:")
    print(f"  Training samples: {len(X_train)}")
    print(f"  Test samples: {len(X_test)}")
    print(f"  Features per sample: {X.shape[1]}")
    print(f"  Number of classes: {len(np.unique(y_encoded))}")

    # Load the trained model
    print("\nLoading trained model...")
    model = tf.keras.models.load_model('real_exercise_tracking_model.h5')
    print("Model loaded successfully!")

    # Evaluate
    print("\nEvaluating model on test set...")
    test_loss, test_accuracy = model.evaluate(X_test, y_test, verbose=0)
    
    # Get predictions
    predictions = model.predict(X_test, verbose=0)
    predicted_classes = np.argmax(predictions, axis=1)
    
    # Calculate detailed metrics
    detailed_accuracy = accuracy_score(y_test, predicted_classes)
    
    print(f"\n=== MODEL PERFORMANCE RESULTS ===")
    print(f"Test Accuracy: {test_accuracy:.4f} ({test_accuracy*100:.2f}%)")
    print(f"Test Loss: {test_loss:.4f}")
    print(f"Detailed Accuracy: {detailed_accuracy:.4f} ({detailed_accuracy*100:.2f}%)")
    
    # Show class distribution
    print(f"\nClass Distribution in Test Set:")
    unique, counts = np.unique(y_test, return_counts=True)
    class_names = label_encoder.classes_
    for i, (cls_idx, count) in enumerate(zip(unique, counts)):
        print(f"  {class_names[cls_idx]}: {count} samples")
    
    # Show classification report
    print(f"\nDetailed Classification Report:")
    print(classification_report(y_test, predicted_classes, 
                              target_names=class_names,
                              zero_division=0))

if __name__ == "__main__":
    evaluate_model()