"""
Example usage of the Exercise Tracking ML Model
This script demonstrates how to use the trained model for exercise tracking
"""
from main import ExerciseTrackerML
from utils.data_generator import ExerciseDataGenerator
from models.exercise_classifier import ExerciseClassifier
import numpy as np

def example_basic_usage():
    """
    Example of basic usage of the exercise tracking model
    """
    print("=== Basic Exercise Tracking Example ===")
    
    # Initialize the tracker
    tracker = ExerciseTrackerML()
    
    # Generate sample data
    features, labels = tracker.generate_sample_data()
    print(f"Generated {len(features)} samples with {len(np.unique(labels))} exercise types")
    
    # Preprocess the data
    features_processed, _ = tracker.preprocess_data(features)
    
    # Train the model
    accuracy = tracker.train_model(features_processed, labels)
    print(f"Model achieved {accuracy:.2f} accuracy on test set")
    
    # Make predictions on new data
    test_features = features_processed[:10]  # Take first 10 samples
    predictions = tracker.predict_exercise(test_features)
    
    print("\nSample predictions:")
    for i, pred in enumerate(predictions):
        print(f"  Sample {i+1}: {pred['exercise']} (confidence: {pred['confidence']:.2f})")
    
    # Count repetitions in a sequence
    rep_count = tracker.count_repetitions(predictions)
    print(f"\nTotal repetitions detected in sequence: {rep_count}")

def example_advanced_usage():
    """
    Example of advanced usage with custom data
    """
    print("\n=== Advanced Exercise Tracking Example ===")
    
    # Create data generator
    generator = ExerciseDataGenerator()
    
    # Generate more complex synthetic data
    sequences, labels = generator.generate_synthetic_video_data(
        num_samples=500, 
        sequence_length=20
    )
    
    print(f"Generated {len(sequences)} temporal sequences")
    
    # Preprocess sequences
    processed_sequences = generator.preprocess_sequences(sequences)
    
    # Initialize classifier for sequence data
    classifier = ExerciseClassifier(
        num_classes=5,
        input_shape=(processed_sequences.shape[1] * processed_sequences.shape[2],)  # Flatten sequence
    )
    
    # Prepare data for training
    n_samples = processed_sequences.shape[0]
    X_flat = processed_sequences.reshape(n_samples, -1)
    
    # Split data
    split_idx = int(0.8 * n_samples)
    X_train, X_test = X_flat[:split_idx], X_flat[split_idx:]
    y_train, y_test = labels[:split_idx], labels[split_idx:]
    
    # Train the model
    print("Training advanced model...")
    history = classifier.train(
        X_train, y_train,
        X_val=X_test, y_val=y_test,
        epochs=20,
        batch_size=32
    )
    
    # Evaluate
    test_predictions = classifier.model.predict(X_test)
    predicted_classes = np.argmax(test_predictions, axis=1)
    
    accuracy = np.mean(predicted_classes == y_test)
    print(f"Advanced model accuracy: {accuracy:.2f}")

def demo_repetition_counting():
    """
    Demonstrate how the repetition counting works
    """
    print("\n=== Repetition Counting Demo ===")
    
    # Initialize tracker
    tracker = ExerciseTrackerML()
    
    # Create a simulated sequence of exercise predictions
    # This simulates detecting exercises over time
    simulated_sequence = []
    
    # Simulate 30 time steps of exercise detection
    for i in range(30):
        if i < 5:
            # No exercise initially
            simulated_sequence.append({"exercise": "unknown", "confidence": 0.1})
        elif 5 <= i < 15:
            # Push-ups with high confidence
            simulated_sequence.append({"exercise": "push-up", "confidence": 0.85})
        elif 15 <= i < 20:
            # Rest period
            simulated_sequence.append({"exercise": "unknown", "confidence": 0.2})
        elif 20 <= i < 30:
            # More push-ups
            simulated_sequence.append({"exercise": "push-up", "confidence": 0.88})
    
    # Count repetitions
    rep_count = tracker.count_repetitions(simulated_sequence)
    
    print(f"Simulated sequence of {len(simulated_sequence)} time steps")
    print(f"Detected exercises: {[item['exercise'] for item in simulated_sequence[:10]]}...")
    print(f"Total repetitions counted: {rep_count}")
    
    # Show how confidence affects counting
    low_conf_sequence = [{"exercise": "push-up", "confidence": 0.3} for _ in range(10)]
    low_conf_rep_count = tracker.count_repetitions(low_conf_sequence)
    
    print(f"With low confidence (0.3): {low_conf_rep_count} repetitions counted")

if __name__ == "__main__":
    print("Exercise Tracking ML Model - Example Usage")
    print("=" * 50)
    
    example_basic_usage()
    example_advanced_usage()
    demo_repetition_counting()
    
    print("\n" + "=" * 50)
    print("Example usage completed!")
    print("\nTo run the full system:")
    print("- Train the model: python train.py")
    print("- Run tests: python test.py")
    print("- Use the prediction interface: python predict.py --mode webcam")
    print("- Or use the CLI: python cli_interface.py predict --mode webcam")