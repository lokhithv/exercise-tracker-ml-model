# Exercise Tracking ML Model

This project implements a machine learning model to track individual exercise counts like push-ups using computer vision and pose estimation techniques.

## Overview

The Exercise Tracking ML Model uses pose estimation to identify and count repetitions of various exercises including:
- Push-ups
- Sit-ups
- Squats
- Jumping jacks
- Other bodyweight exercises

The system analyzes video input in real-time to:
- Detect which exercise is being performed
- Track exercise form and quality
- Count repetitions accurately
- Provide feedback on performance

## Architecture

The system consists of several key components:

1. **Pose Estimation Module**: Uses MediaPipe to extract human pose landmarks from video frames
2. **Feature Extraction**: Processes pose landmarks to extract relevant features for exercise recognition
3. **Classification Model**: Neural network that identifies the type of exercise being performed
4. **Repetition Counter**: Algorithm that counts repetitions based on movement patterns
5. **User Interface**: Real-time visualization and feedback system

## Installation

### Prerequisites
- Python 3.7 or higher
- pip package manager

### Method 1: Using the setup script (Recommended for Windows)

1. Run the installation script:
   - On Windows: Double-click `install_deps.bat` or run `install_deps.ps1` in PowerShell

### Method 2: Manual installation

1. Clone the repository:
```bash
git clone <repository-url>
cd exercise_tracker
```

2. Install dependencies:
```bash
pip install -r requirements.txt
```

Or use the CLI to install:
```bash
python cli_interface.py install
```

### Method 3: Using the setup.py script

```bash
python setup.py
```

### Required Dependencies

The following packages will be installed:
- numpy: For numerical computations
- pandas: For data manipulation
- scikit-learn: For traditional ML algorithms
- tensorflow: For neural network implementation
- opencv-python: For computer vision operations
- mediapipe: For pose estimation
- matplotlib/seaborn: For data visualization
- pytest: For testing
- jupyter: For interactive development

## Usage

### Training the Model
```bash
python cli_interface.py train
```

### Running Tests
```bash
python cli_interface.py test
```

### Real-time Exercise Tracking
```bash
# Using webcam
python cli_interface.py predict --mode webcam

# Using video file
python cli_interface.py predict --mode video --video-path path/to/video.mp4
```

## Project Structure

```
exercise_tracker/
├── data/                    # Data storage directory
├── models/                  # ML model implementations
│   └── exercise_classifier.py # Exercise classification models
├── utils/                   # Utility functions
│   ├── data_processor.py    # Pose feature extraction
│   └── data_generator.py    # Synthetic data generation
├── tests/                   # Test files
├── main.py                 # Main entry point with example usage
├── train.py                # Training script
├── test.py                 # Testing script
├── predict.py              # Prediction interface
├── cli_interface.py        # Command line interface
├── requirements.txt        # Dependencies
└── README.md               # This file
```

## How It Works

1. **Pose Detection**: The system uses MediaPipe Pose to detect human keypoints in real-time
2. **Feature Extraction**: Relevant features are extracted from the pose landmarks to represent the exercise being performed
3. **Classification**: A trained neural network classifies the current activity as one of the supported exercises
4. **Repetition Counting**: The system analyzes movement patterns to count completed repetitions
5. **Feedback**: Visual feedback is provided showing the detected exercise, confidence level, and repetition count

## Model Details

The exercise tracking model uses a combination of:
- Convolutional layers for spatial feature extraction
- LSTM layers for temporal pattern recognition
- Dense layers for final classification

The model is trained on synthetic data that simulates various exercise patterns to recognize different exercise types and count repetitions based on movement dynamics.

## Customization

To adapt the model for different exercises or improve accuracy:
1. Collect real exercise data with labeled repetitions
2. Modify the `ExerciseDataGenerator` to create more realistic training data
3. Retrain the model using the training script
4. Adjust the repetition counting algorithm in `RepetitionCounter`

## Contributing

Contributions are welcome! Feel free to submit issues or pull requests to improve the model's accuracy, add new exercises, or enhance the user interface.

## License

This project is licensed under the MIT License - see the LICENSE file for details.