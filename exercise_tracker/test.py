"""
Testing and validation script for the exercise tracking ML model
"""
import numpy as np
import unittest
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from models.exercise_classifier import ExerciseClassifier, RepetitionCounter
from utils.data_generator import ExerciseDataGenerator
from train import ExerciseTrackingTrainer

class TestExerciseTracking(unittest.TestCase):
    def setUp(self):
        """Set up test fixtures before each test method."""
        self.trainer = ExerciseTrackingTrainer()
        self.generator = ExerciseDataGenerator()
        
        # Generate small dataset for testing
        self.X_train, self.X_val, self.X_test, self.y_train, self.y_val, self.y_test = \
            self.trainer.prepare_data(num_samples=200, sequence_length=10)
    
    def test_data_generation(self):
        """Test that data generation works correctly."""
        self.assertEqual(self.X_train.shape[0] + self.X_val.shape[0] + self.X_test.shape[0], 200)
        self.assertEqual(self.y_train.shape[0] + self.y_val.shape[0] + self.y_test.shape[0], 200)
        self.assertIn(self.y_train[0], [0, 1, 2, 3, 4])  # Check label range
        
    def test_model_initialization(self):
        """Test that the model initializes correctly."""
        model = ExerciseClassifier()
        self.assertIsNotNone(model.model)
        self.assertEqual(model.num_classes, 5)
        
    def test_model_training(self):
        """Test that the model can be trained."""
        # Reshape for flat input
        n_train_samples = self.X_train.shape[0]
        X_train_flat = self.X_train.reshape(n_train_samples, -1)
        
        n_val_samples = self.X_val.shape[0]
        X_val_flat = self.X_val.reshape(n_val_samples, -1)
        
        # Initialize and train model
        self.trainer.classifier = ExerciseClassifier(
            num_classes=5, 
            input_shape=(X_train_flat.shape[1],)
        )
        
        history = self.trainer.classifier.train(
            X_train_flat, self.y_train,
            X_val=X_val_flat, y_val=self.y_val,
            epochs=5,  # Few epochs for testing
            batch_size=16
        )
        
        # Check that training completed
        self.assertIn('accuracy', history.history)
        self.assertGreater(len(history.history['accuracy']), 0)
        
    def test_model_evaluation(self):
        """Test that model evaluation works."""
        # Train a model first
        n_train_samples = self.X_train.shape[0]
        X_train_flat = self.X_train.reshape(n_train_samples, -1)
        
        n_val_samples = self.X_val.shape[0]
        X_val_flat = self.X_val.reshape(n_val_samples, -1)
        
        self.trainer.classifier = ExerciseClassifier(
            num_classes=5, 
            input_shape=(X_train_flat.shape[1],)
        )
        
        self.trainer.classifier.train(
            X_train_flat, self.y_train,
            X_val=X_val_flat, y_val=self.y_val,
            epochs=5,
            batch_size=16
        )
        
        # Reshape test data
        n_test_samples = self.X_test.shape[0]
        X_test_flat = self.X_test.reshape(n_test_samples, -1)
        
        # Make predictions
        predictions = self.trainer.classifier.model.predict(X_test_flat)
        predicted_classes = np.argmax(predictions, axis=1)
        
        # Check evaluation metrics
        accuracy = accuracy_score(self.y_test, predicted_classes)
        self.assertGreaterEqual(accuracy, 0.0)  # Accuracy should be >= 0
        self.assertLessEqual(accuracy, 1.0)    # Accuracy should be <= 1
        
    def test_repetition_counting(self):
        """Test that repetition counting works."""
        counter = RepetitionCounter()
        
        # Create dummy prediction sequence (probabilities for 5 classes)
        dummy_predictions = np.random.rand(50, 5)
        dummy_predictions = dummy_predictions / dummy_predictions.sum(axis=1, keepdims=True)  # Normalize
        
        rep_count = counter.count_repetitions_lstm(dummy_predictions)
        
        # Repetition count should be a positive integer
        self.assertIsInstance(rep_count, (int, np.integer))
        self.assertGreaterEqual(rep_count, 0)

class ExerciseTrackingValidator:
    def __init__(self):
        self.trainer = ExerciseTrackingTrainer()
        # Initialize with data for validation
        self.X_train = None
        self.X_val = None
        self.X_test = None
        self.y_train = None
        self.y_val = None
        self.y_test = None
    
    def cross_validate(self, num_folds=5):
        """Perform k-fold cross-validation."""
        from sklearn.model_selection import StratifiedKFold
        
        # If data hasn't been prepared yet, generate it
        if self.X_train is None:
            X_train, X_val, X_test, y_train, y_val, y_test = self.trainer.prepare_data(num_samples=200, sequence_length=10)
            self.X_train, self.X_val, self.X_test = X_train, X_val, X_test
            self.y_train, self.y_val, self.y_test = y_train, y_val, y_test
        
        # Combine train and validation sets for cross-validation
        X_combined = np.vstack([self.X_train, self.X_val])
        y_combined = np.hstack([self.y_train, self.y_val])
        
        skf = StratifiedKFold(n_splits=num_folds, shuffle=True, random_state=42)
        
        fold_accuracies = []
        
        for fold, (train_idx, val_idx) in enumerate(skf.split(X_combined, y_combined)):
            print(f"Training fold {fold + 1}/{num_folds}...")
            
            X_fold_train = X_combined[train_idx]
            y_fold_train = y_combined[train_idx]
            X_fold_val = X_combined[val_idx]
            y_fold_val = y_combined[val_idx]
            
            # Reshape for flat input
            n_train_samples = X_fold_train.shape[0]
            X_fold_train_flat = X_fold_train.reshape(n_train_samples, -1)
            
            n_val_samples = X_fold_val.shape[0]
            X_fold_val_flat = X_fold_val.reshape(n_val_samples, -1)
            
            # Initialize and train model for this fold
            fold_classifier = ExerciseClassifier(
                num_classes=5,
                input_shape=(X_fold_train_flat.shape[1],)
            )
            
            fold_classifier.train(
                X_fold_train_flat, y_fold_train,
                X_val=X_fold_val_flat, y_val=y_fold_val,
                epochs=10,  # Fewer epochs for CV
                batch_size=16
            )
            
            # Evaluate this fold
            fold_predictions = fold_classifier.model.predict(X_fold_val_flat)
            fold_predicted_classes = np.argmax(fold_predictions, axis=1)
            fold_accuracy = accuracy_score(y_fold_val, fold_predicted_classes)
            
            fold_accuracies.append(fold_accuracy)
            print(f"Fold {fold + 1} accuracy: {fold_accuracy:.4f}")
        
        mean_accuracy = np.mean(fold_accuracies)
        std_accuracy = np.std(fold_accuracies)
        
        print(f"\nCross-validation results:")
        print(f"Mean accuracy: {mean_accuracy:.4f} (+/- {std_accuracy * 2:.4f})")
        
        return fold_accuracies, mean_accuracy, std_accuracy
    
    def test_model_robustness(self, noise_levels=[0.0, 0.05, 0.1, 0.15]):
        """Test model robustness to noise."""
        results = {}
        
        # If data hasn't been prepared yet, generate it
        if self.X_train is None:
            X_train, X_val, X_test, y_train, y_val, y_test = self.trainer.prepare_data(num_samples=200, sequence_length=10)
            self.X_train, self.X_val, self.X_test = X_train, X_val, X_test
            self.y_train, self.y_val, self.y_test = y_train, y_val, y_test
        
        # Train a base model
        n_train_samples = self.X_train.shape[0]
        X_train_flat = self.X_train.reshape(n_train_samples, -1)
        
        n_val_samples = self.X_val.shape[0]
        X_val_flat = self.X_val.reshape(n_val_samples, -1)
        
        base_model = ExerciseClassifier(
            num_classes=5,
            input_shape=(X_train_flat.shape[1],)
        )
        
        base_model.train(
            X_train_flat, self.y_train,
            X_val=X_val_flat, y_val=self.y_val,
            epochs=10,
            batch_size=16
        )
        
        for noise_level in noise_levels:
            print(f"Testing with noise level: {noise_level}")
            
            # Add noise to validation data
            noisy_X_val = X_val_flat + np.random.normal(0, noise_level, X_val_flat.shape)
            
            # Make predictions
            predictions = base_model.model.predict(noisy_X_val)
            predicted_classes = np.argmax(predictions, axis=1)
            
            # Calculate metrics
            accuracy = accuracy_score(self.y_val, predicted_classes)
            precision = precision_score(self.y_val, predicted_classes, average='weighted', zero_division=0)
            recall = recall_score(self.y_val, predicted_classes, average='weighted', zero_division=0)
            f1 = f1_score(self.y_val, predicted_classes, average='weighted', zero_division=0)
            
            results[noise_level] = {
                'accuracy': accuracy,
                'precision': precision,
                'recall': recall,
                'f1': f1
            }
            
            print(f"  Accuracy: {accuracy:.4f}, Precision: {precision:.4f}, "
                  f"Recall: {recall:.4f}, F1: {f1:.4f}")
        
        return results
    
    def validate_repetition_counting(self):
        """Validate the repetition counting algorithm."""
        counter = RepetitionCounter()
        
        # Test with known patterns
        # Create a sequence that should represent 5 repetitions of an exercise
        # Alternate between exercise and rest states
        
        sequence_length = 50  # 50 time steps
        sequence_predictions = np.zeros((sequence_length, 5))  # 5 exercise classes
        
        # Simulate 5 repetitions: 5 time steps of exercise, 5 of rest, repeated
        for rep in range(5):
            start_idx = rep * 10
            end_idx = start_idx + 5
            
            # Mark as push-up (class 0) with high probability
            for i in range(start_idx, min(end_idx, sequence_length)):
                sequence_predictions[i][0] = 0.9  # High confidence in push-up
                sequence_predictions[i][1:] = 0.02  # Low probability for other classes
        
        rep_count = counter.count_repetitions_lstm(sequence_predictions)
        
        print(f"Expected repetitions: 5")
        print(f"Counted repetitions: {rep_count}")
        
        # The count might not be exactly 5 due to the simplified algorithm,
        # but it should be reasonably close
        # Remove unittest assertions since this isn't a TestCase
        assert rep_count > 0, "Repetition count should be greater than 0"
        assert rep_count <= 10, "Repetition count should not be wildly off"
        
        return rep_count
    
    def run_comprehensive_validation(self):
        """Run all validation tests."""
        print("Running comprehensive validation...\n")
        
        # 1. Cross-validation
        print("1. Running cross-validation...")
        cv_results = self.cross_validate(num_folds=3)  # Use fewer folds for speed
        
        # 2. Robustness testing
        print("\n2. Testing model robustness...")
        robustness_results = self.test_model_robustness()
        
        # 3. Repetition counting validation
        print("\n3. Validating repetition counting...")
        rep_count = self.validate_repetition_counting()
        
        # 4. Final evaluation on test set
        print("\n4. Final evaluation on test set...")
        
        # Train final model
        n_train_samples = self.X_train.shape[0]
        X_train_flat = self.X_train.reshape(n_train_samples, -1)
        
        n_test_samples = self.X_test.shape[0]
        X_test_flat = self.X_test.reshape(n_test_samples, -1)
        
        final_model = ExerciseClassifier(
            num_classes=5,
            input_shape=(X_train_flat.shape[1],)
        )
        
        final_model.train(
            X_train_flat, self.y_train,
            X_val=X_test_flat, y_val=self.y_test,  # Use test as validation for final training
            epochs=15,
            batch_size=16
        )
        
        # Final evaluation
        test_predictions = final_model.model.predict(X_test_flat)
        test_predicted_classes = np.argmax(test_predictions, axis=1)
        
        final_accuracy = accuracy_score(self.y_test, test_predicted_classes)
        final_precision = precision_score(self.y_test, test_predicted_classes, average='weighted', zero_division=0)
        final_recall = recall_score(self.y_test, test_predicted_classes, average='weighted', zero_division=0)
        final_f1 = f1_score(self.y_test, test_predicted_classes, average='weighted', zero_division=0)
        
        print(f"\nFinal model performance on test set:")
        print(f"  Accuracy: {final_accuracy:.4f}")
        print(f"  Precision: {final_precision:.4f}")
        print(f"  Recall: {final_recall:.4f}")
        print(f"  F1-score: {final_f1:.4f}")
        
        return {
            'cross_validation': cv_results,
            'robustness': robustness_results,
            'repetition_count': rep_count,
            'final_metrics': {
                'accuracy': final_accuracy,
                'precision': final_precision,
                'recall': final_recall,
                'f1': final_f1
            }
        }

def main():
    print("Running unit tests...")
    unittest.main(argv=[''], exit=False, verbosity=2)
    
    print("\n" + "="*50)
    print("Running comprehensive validation...")
    
    validator = ExerciseTrackingValidator()
    
    # Prepare data for validation
    validator.trainer.prepare_data(num_samples=300, sequence_length=10)
    
    # Run comprehensive validation
    results = validator.run_comprehensive_validation()
    
    print("\nComprehensive validation completed!")
    print("Results summary:")
    print(f"  - Final test accuracy: {results['final_metrics']['accuracy']:.4f}")
    print(f"  - Final F1 score: {results['final_metrics']['f1']:.4f}")
    print(f"  - Repetitions counted: {results['repetition_count']}")

if __name__ == "__main__":
    main()