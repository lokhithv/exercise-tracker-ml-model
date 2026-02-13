"""
Exercise Classification Model
Implements a neural network for classifying exercises and counting repetitions
"""
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
import numpy as np
import pandas as pd

class ExerciseClassifier:
    def __init__(self, num_classes=5, input_shape=(10,)):  # 5 classes: push-up, sit-up, squat, jumping-jack, no-exercise
        self.num_classes = num_classes
        self.input_shape = input_shape
        self.model = self._build_model()
        
    def _build_model(self):
        """
        Build the neural network model
        """
        # Check if input_shape is for sequence data (3D) or flat data (2D)
        if len(self.input_shape) == 3:  # (sequence_length, features) - for video sequences
            # Use temporal model for sequence data
            model = keras.Sequential([
                layers.TimeDistributed(layers.Dense(64, activation='relu'), input_shape=self.input_shape),
                layers.TimeDistributed(layers.Dropout(0.3)),
                layers.LSTM(64, return_sequences=True, dropout=0.3),
                layers.LSTM(32, dropout=0.3),
                layers.Dense(64, activation='relu'),
                layers.Dropout(0.3),
                layers.Dense(32, activation='relu'),
                layers.Dense(self.num_classes, activation='softmax')
            ])
        else:  # (features,) - for single frame data
            model = keras.Sequential([
                layers.Dense(128, activation='relu', input_shape=self.input_shape),
                layers.Dropout(0.3),
                layers.Dense(64, activation='relu'),
                layers.Dropout(0.3),
                layers.Dense(32, activation='relu'),
                layers.Dense(self.num_classes, activation='softmax')
            ])
        
        model.compile(
            optimizer='adam',
            loss='sparse_categorical_crossentropy',
            metrics=['accuracy']
        )
        
        return model
    
    def train(self, X_train, y_train, X_val=None, y_val=None, epochs=50, batch_size=32):
        """
        Train the model
        """
        callbacks = [
            keras.callbacks.EarlyStopping(patience=10, restore_best_weights=True),
            keras.callbacks.ReduceLROnPlateau(factor=0.5, patience=5)
        ]
        
        validation_data = (X_val, y_val) if X_val is not None and y_val is not None else None
        
        history = self.model.fit(
            X_train, y_train,
            validation_data=validation_data,
            epochs=epochs,
            batch_size=batch_size,
            callbacks=callbacks,
            verbose=1
        )
        
        return history
    
    def predict(self, X):
        """
        Make predictions on new data
        """
        return self.model.predict(X)
    
    def evaluate(self, X_test, y_test):
        """
        Evaluate the model
        """
        return self.model.evaluate(X_test, y_test)


class RepetitionCounter:
    def __init__(self):
        self.exercise_threshold = 0.7  # Confidence threshold for considering an exercise
        self.transition_threshold = 5  # Minimum frames to consider a transition
        
    def count_repetitions_lstm(self, sequence_predictions):
        """
        Count repetitions using LSTM-based approach
        sequence_predictions: array of shape (sequence_length, num_classes) with probabilities
        """
        if len(sequence_predictions) == 0:
            return 0
            
        # Convert probabilities to class predictions
        predicted_classes = np.argmax(sequence_predictions, axis=1)
        predicted_probs = np.max(sequence_predictions, axis=1)
        
        # Identify exercise segments (above threshold)
        exercise_mask = predicted_probs >= self.exercise_threshold
        
        # Find contiguous exercise segments
        exercise_segments = self._find_contiguous_segments(predicted_classes, exercise_mask)
        
        # Count repetitions within each segment
        total_reps = 0
        for segment in exercise_segments:
            reps_in_segment = self._count_reps_in_segment(segment)
            total_reps += reps_in_segment
            
        return total_reps
    
    def _find_contiguous_segments(self, classes, mask):
        """
        Find contiguous segments of the same exercise class
        """
        segments = []
        current_segment = []
        
        for i in range(len(classes)):
            if mask[i]:
                if current_segment and current_segment[-1]['class'] != classes[i]:
                    # New class within exercise period, save previous segment
                    segments.append(current_segment)
                    current_segment = [{'class': classes[i], 'index': i}]
                else:
                    current_segment.append({'class': classes[i], 'index': i})
            else:
                if current_segment:
                    segments.append(current_segment)
                    current_segment = []
                    
        if current_segment:
            segments.append(current_segment)
            
        return segments
    
    def _count_reps_in_segment(self, segment):
        """
        Count repetitions within a single exercise segment
        This is a simplified approach - in practice, this would analyze movement patterns
        """
        if not segment:
            return 0
            
        # For this example, we'll count transitions between different phases
        # of the same exercise (e.g., up/down for push-ups)
        exercise_class = segment[0]['class']
        
        # This is a placeholder - in a real implementation, we would analyze
        # the specific movement patterns for each exercise type
        if exercise_class == 0:  # push-up
            return self._count_pushup_reps(segment)
        elif exercise_class == 1:  # sit-up
            return self._count_situp_reps(segment)
        elif exercise_class == 2:  # squat
            return self._count_squat_reps(segment)
        else:
            # For other exercises, estimate based on duration
            return max(1, len(segment) // 10)  # Rough estimate
    
    def _count_pushup_reps(self, segment):
        """
        Count push-up repetitions by analyzing movement patterns
        """
        # Placeholder implementation
        # In reality, this would analyze the up/down motion
        return max(1, len(segment) // 8)
    
    def _count_situp_reps(self, segment):
        """
        Count sit-up repetitions by analyzing movement patterns
        """
        # Placeholder implementation
        # In reality, this would analyze the up/down motion
        return max(1, len(segment) // 12)
    
    def _count_squat_reps(self, segment):
        """
        Count squat repetitions by analyzing movement patterns
        """
        # Placeholder implementation
        # In reality, this would analyze the up/down motion
        return max(1, len(segment) // 10)


def create_temporal_model(input_shape, num_classes):
    """
    Create a model that considers temporal information for exercise recognition
    """
    model_input = keras.Input(shape=input_shape)  # Shape: (sequence_length, features)
    
    # Process each time step with dense layers
    x = layers.TimeDistributed(layers.Dense(64, activation='relu'))(model_input)
    x = layers.TimeDistributed(layers.Dropout(0.3))(x)
    
    # Apply LSTM to capture temporal dependencies
    x = layers.LSTM(64, return_sequences=True, dropout=0.3)(x)
    x = layers.LSTM(32, dropout=0.3)(x)
    
    # Final classification layer
    output = layers.Dense(num_classes, activation='softmax')(x)
    
    model = keras.Model(inputs=model_input, outputs=output)
    model.compile(
        optimizer='adam',
        loss='sparse_categorical_crossentropy',
        metrics=['accuracy']
    )
    
    return model