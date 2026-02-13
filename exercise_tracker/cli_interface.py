"""
Command Line Interface for the Exercise Tracking ML Model
Provides easy-to-use commands for training, testing, and running the model
"""
import argparse
import sys
import os
import subprocess
from pathlib import Path

def train_model(args):
    """Train the exercise tracking model."""
    print("Starting model training...")
    
    # Import and run training
    from train import main as train_main
    train_main()
    
    print("Model training completed!")

def test_model(args):
    """Run tests on the exercise tracking model."""
    print("Running model tests...")
    
    # Import and run tests
    from test import main as test_main
    test_main()
    
    print("Model testing completed!")

def run_prediction(args):
    """Run the prediction interface."""
    print("Starting prediction interface...")
    
    # Import and run prediction
    from predict import main as predict_main
    import sys
    # Pass the arguments to the prediction module
    sys.argv = ['predict.py'] + sys.argv[2:]  # Reconstruct argv for predict module
    
    # Since we can't easily reconfigure sys.argv for the predict module,
    # we'll call it differently
    from predict import ExerciseTrackerInterface
    
    if args.mode == 'webcam':
        tracker = ExerciseTrackerInterface()
        tracker.process_video_stream(0)  # 0 for default webcam
    elif args.mode == 'video' and args.video_path:
        tracker = ExerciseTrackerInterface()
        tracker.process_video_file(args.video_path)
    else:
        print("Please specify either --mode webcam or --mode video with --video-path")

def install_dependencies(args):
    """Install required dependencies."""
    print("Installing dependencies...")
    
    req_file = Path(__file__).parent / "requirements.txt"
    if req_file.exists():
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-r", str(req_file)])
        print("Dependencies installed successfully!")
    else:
        print(f"Requirements file not found at {req_file}")

def show_help(args):
    """Show help information."""
    print("""
Exercise Tracker ML Model - Command Line Interface

Commands:
  train       Train the exercise tracking model
  test        Run tests on the model
  predict     Run the prediction interface
  install     Install required dependencies
  help        Show this help message

Examples:
  python cli_interface.py train
  python cli_interface.py test
  python cli_interface.py predict --mode webcam
  python cli_interface.py predict --mode video --video-path my_video.mp4
  python cli_interface.py install
    """)

def main():
    parser = argparse.ArgumentParser(description='Exercise Tracker ML Model CLI')
    parser.add_argument('command', nargs='?', default='help', 
                        help='Command to execute: train, test, predict, install, help')
    
    # Subparsers for different commands
    subparsers = parser.add_subparsers(dest='subcommand')
    
    # Predict command arguments
    predict_parser = subparsers.add_parser('predict', help='Run prediction interface')
    predict_parser.add_argument('--mode', choices=['webcam', 'video'], default='webcam',
                               help='Prediction mode: webcam or video file')
    predict_parser.add_argument('--video-path', type=str,
                               help='Path to video file (required if mode is video)')
    
    # Parse arguments
    args = parser.parse_args()
    
    # Execute command based on input
    if args.command == 'train':
        train_model(args)
    elif args.command == 'test':
        test_model(args)
    elif args.command == 'predict':
        run_prediction(args)
    elif args.command == 'install':
        install_dependencies(args)
    elif args.command == 'help' or args.command is None:
        show_help(args)
    else:
        print(f"Unknown command: {args.command}")
        show_help(None)

if __name__ == "__main__":
    main()