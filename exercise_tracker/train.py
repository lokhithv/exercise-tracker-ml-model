"""
Training script for the exercise tracking ML model
"""
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
import matplotlib
matplotlib.use('Agg')  # Use non-GUI backend
import matplotlib.pyplot as plt
import seaborn as sns
import pickle
import os
from models.exercise_classifier import ExerciseClassifier, RepetitionCounter, create_temporal_model
from utils.data_generator import ExerciseDataGenerator
import tensorflow as tf

class ExerciseTrackingTrainer:
    def __init__(self):
        self.classifier = None
        self.repetition_counter = RepetitionCounter()
        self.data_generator = ExerciseDataGenerator()
        self.history = None
        
    def prepare_data(self, num_samples=2000, sequence_length=15):
        """
        Prepare training data
        """
        print("Generating synthetic exercise data...")
        sequences, labels = self.data_generator.generate_synthetic_video_data(
            num_samples=num_samples, 
            sequence_length=sequence_length
        )
        
        print(f"Generated {len(sequences)} sequences with shape {sequences.shape}")
        
        # Preprocess sequences
        print("Preprocessing sequences...")
        processed_sequences = self.data_generator.preprocess_sequences(sequences)
        
        # Split the data
        X_train, X_val, X_test, y_train, y_val, y_test = self.data_generator.create_training_validation_split(
            processed_sequences, labels
        )
        
        print(f"Training set: {X_train.shape}, Validation set: {X_val.shape}, Test set: {X_test.shape}")
        
        return X_train, X_val, X_test, y_train, y_val, y_test
    
    def train_exercise_classifier(self, X_train, y_train, X_val, y_val, epochs=50):
        """
        Train the exercise classification model
        """
        print("Initializing exercise classifier...")
        
        # Reshape data for the classifier (flatten sequences)
        n_samples, seq_len, n_features = X_train.shape
        X_train_flat = X_train.reshape(n_samples, -1)
        
        n_val_samples = X_val.shape[0]
        X_val_flat = X_val.reshape(n_val_samples, -1)
        
        # Initialize and train the model
        self.classifier = ExerciseClassifier(
            num_classes=5, 
            input_shape=(X_train_flat.shape[1],)
        )
        
        print("Training the model...")
        self.history = self.classifier.train(
            X_train_flat, y_train,
            X_val=X_val_flat, y_val=y_val,
            epochs=epochs,
            batch_size=32
        )
        
        return self.history
    
    def train_temporal_model(self, X_train, y_train, X_val, y_val, epochs=50):
        """
        Train a model that considers temporal information
        """
        print("Training temporal model...")
        
        # Create temporal model
        self.temporal_model = create_temporal_model(
            input_shape=(X_train.shape[1], X_train.shape[2]), 
            num_classes=5
        )
        
        # Train the model
        self.temporal_history = self.temporal_model.fit(
            X_train, y_train,
            validation_data=(X_val, y_val),
            epochs=epochs,
            batch_size=16,
            verbose=1
        )
        
        return self.temporal_history
    
    def evaluate_model(self, X_test, y_test):
        """
        Evaluate the trained model
        """
        if self.classifier is None:
            raise ValueError("Model not trained yet!")
        
        # Reshape test data
        n_test_samples = X_test.shape[0]
        X_test_flat = X_test.reshape(n_test_samples, -1)
        
        # Make predictions
        predictions = self.classifier.model.predict(X_test_flat)
        predicted_classes = np.argmax(predictions, axis=1)
        
        # Calculate accuracy
        accuracy = accuracy_score(y_test, predicted_classes)
        print(f"Test Accuracy: {accuracy:.4f}")
        
        # Print detailed classification report
        label_names = ['Push-up', 'Sit-up', 'Squat', 'Jumping-jack', 'No-exercise']
        print("\nClassification Report:")
        print(classification_report(y_test, predicted_classes, target_names=label_names))
        
        # Plot confusion matrix
        cm = confusion_matrix(y_test, predicted_classes)
        plt.figure(figsize=(8, 6))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                   xticklabels=label_names, yticklabels=label_names)
        plt.title('Confusion Matrix')
        plt.ylabel('True Label')
        plt.xlabel('Predicted Label')
        plt.tight_layout()
        plt.savefig('confusion_matrix.png')
        plt.close()  # Close the figure to free memory
        
        return accuracy, predictions
    
    def evaluate_temporal_model(self, X_test, y_test):
        """
        Evaluate the temporal model
        """
        if hasattr(self, 'temporal_model'):
            # Make predictions
            predictions = self.temporal_model.predict(X_test)
            predicted_classes = np.argmax(predictions, axis=1)
            
            # Calculate accuracy
            accuracy = accuracy_score(y_test, predicted_classes)
            print(f"Temporal Model Test Accuracy: {accuracy:.4f}")
            
            # Print detailed classification report
            label_names = ['Push-up', 'Sit-up', 'Squat', 'Jumping-jack', 'No-exercise']
            print("\nTemporal Model Classification Report:")
            print(classification_report(y_test, predicted_classes, target_names=label_names))
            
            return accuracy, predictions
        else:
            print("Temporal model not trained yet!")
            return None, None
    
    def plot_training_history(self):
        """
        Plot training history
        """
        if self.history is None:
            print("No training history to plot!")
            return
        
        fig, axes = plt.subplots(2, 2, figsize=(12, 10))
        
        # Plot training & validation accuracy
        axes[0, 0].plot(self.history.history['accuracy'], label='Training Accuracy')
        if 'val_accuracy' in self.history.history:
            axes[0, 0].plot(self.history.history['val_accuracy'], label='Validation Accuracy')
        axes[0, 0].set_title('Model Accuracy')
        axes[0, 0].set_xlabel('Epoch')
        axes[0, 0].set_ylabel('Accuracy')
        axes[0, 0].legend()
        
        # Plot training & validation loss
        axes[0, 1].plot(self.history.history['loss'], label='Training Loss')
        if 'val_loss' in self.history.history:
            axes[0, 1].plot(self.history.history['val_loss'], label='Validation Loss')
        axes[0, 1].set_title('Model Loss')
        axes[0, 1].set_xlabel('Epoch')
        axes[0, 1].set_ylabel('Loss')
        axes[0, 1].legend()
        
        if hasattr(self, 'temporal_history') and self.temporal_history is not None:
            # Plot temporal model accuracy
            axes[1, 0].plot(self.temporal_history.history['accuracy'], label='Temporal Training Accuracy')
            axes[1, 0].plot(self.temporal_history.history['val_accuracy'], label='Temporal Validation Accuracy')
            axes[1, 0].set_title('Temporal Model Accuracy')
            axes[1, 0].set_xlabel('Epoch')
            axes[1, 0].set_ylabel('Accuracy')
            axes[1, 0].legend()
            
            # Plot temporal model loss
            axes[1, 1].plot(self.temporal_history.history['loss'], label='Temporal Training Loss')
            axes[1, 1].plot(self.temporal_history.history['val_loss'], label='Temporal Validation Loss')
            axes[1, 1].set_title('Temporal Model Loss')
            axes[1, 1].set_xlabel('Epoch')
            axes[1, 1].set_ylabel('Loss')
            axes[1, 1].legend()
        else:
            axes[1, 0].text(0.5, 0.5, 'Temporal model\nnot trained', 
                           horizontalalignment='center', verticalalignment='center',
                           transform=axes[1, 0].transAxes, fontsize=14)
            axes[1, 1].text(0.5, 0.5, 'Temporal model\nnot trained', 
                           horizontalalignment='center', verticalalignment='center',
                           transform=axes[1, 1].transAxes, fontsize=14)
        
        plt.tight_layout()
        plt.savefig('training_history.png')
        plt.close()  # Close the figure to free memory
    
    def count_exercise_repetitions(self, sequence_predictions):
        """
        Count repetitions from a sequence of predictions
        """
        if self.repetition_counter is None:
            self.repetition_counter = RepetitionCounter()
        
        rep_count = self.repetition_counter.count_repetitions_lstm(sequence_predictions)
        return rep_count
    
    def save_model(self, filepath):
        """
        Save the trained model
        """
        if self.classifier is None:
            raise ValueError("No model to save!")
        
        # Save the Keras model
        self.classifier.model.save(filepath)
        print(f"Model saved to {filepath}")
    
    def load_model(self, filepath):
        """
        Load a trained model
        """
        self.classifier = ExerciseClassifier()
        self.classifier.model = tf.keras.models.load_model(filepath)
        print(f"Model loaded from {filepath}")

def main():
    trainer = ExerciseTrackingTrainer()
    
    # Prepare data
    X_train, X_val, X_test, y_train, y_val, y_test = trainer.prepare_data(
        num_samples=2000, 
        sequence_length=15
    )
    
    # Train the classifier model
    trainer.train_exercise_classifier(X_train, y_train, X_val, y_val, epochs=30)
    
    # Train the temporal model
    trainer.train_temporal_model(X_train, y_train, X_val, y_val, epochs=30)
    
    # Evaluate both models
    print("\nEvaluating Classifier Model:")
    trainer.evaluate_model(X_test, y_test)
    
    print("\nEvaluating Temporal Model:")
    trainer.evaluate_temporal_model(X_test, y_test)
    
    # Plot training history
    trainer.plot_training_history()
    
    # Demonstrate repetition counting
    print("\nDemonstrating repetition counting...")
    
    # Generate sample predictions for a push-up sequence
    sample_sequence = X_test[:50]  # Take first 50 samples
    n_samples_seq = sample_sequence.shape[0]
    sample_sequence_flat = sample_sequence.reshape(n_samples_seq, -1)
    
    # Get predictions from the classifier model
    sequence_preds = trainer.classifier.model.predict(sample_sequence_flat)
    
    # Count repetitions
    rep_count = trainer.count_exercise_repetitions(sequence_preds)
    print(f"Number of repetitions detected: {rep_count}")
    
    # Save the model
    trainer.save_model("exercise_tracking_model.h5")
    
    print("\nTraining completed successfully!")

if __name__ == "__main__":
    main()