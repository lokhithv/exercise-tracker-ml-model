Write-Host "Installing Exercise Tracking ML Model Dependencies" -ForegroundColor Green
Write-Host "=================================================" -ForegroundColor Green

# Check if Python is available
try {
    $pythonVersion = python --version 2>&1
    Write-Host "Python version: $pythonVersion" -ForegroundColor Yellow
}
catch {
    Write-Host "Error: Python is not installed or not in PATH" -ForegroundColor Red
    Write-Host "Please install Python 3.7 or higher and add it to PATH" -ForegroundColor Red
    Pause
    exit 1
}

Write-Host "`nUpgrading pip..." -ForegroundColor Cyan
try {
    python -m pip install --upgrade pip
}
catch {
    Write-Host "Warning: Failed to upgrade pip, continuing anyway" -ForegroundColor Yellow
}

Write-Host "`nInstalling required packages from requirements.txt..." -ForegroundColor Cyan
try {
    pip install -r requirements.txt
}
catch {
    Write-Host "Error occurred during installation" -ForegroundColor Red
    Pause
    exit 1
}

Write-Host "`nInstalling additional packages..." -ForegroundColor Cyan
try {
    pip install --upgrade tensorflow opencv-python mediapipe
}
catch {
    Write-Host "Error occurred during additional package installation" -ForegroundColor Red
    Pause
    exit 1
}

Write-Host "`nVerifying installations..." -ForegroundColor Cyan

# Test importing critical packages
try {
    python -c "import numpy; print('numpy: ' + numpy.__version__)"
    Write-Host "numpy: OK" -ForegroundColor Green
}
catch {
    Write-Host "Error importing numpy" -ForegroundColor Red
    Pause
    exit 1
}

try {
    python -c "import cv2; print('opencv: ' + cv2.__version__)"
    Write-Host "opencv: OK" -ForegroundColor Green
}
catch {
    Write-Host "Error importing opencv" -ForegroundColor Red
    Pause
    exit 1
}

try {
    python -c "import mediapipe; print('mediapipe: OK')"
    Write-Host "mediapipe: OK" -ForegroundColor Green
}
catch {
    Write-Host "Error importing mediapipe" -ForegroundColor Red
    Pause
    exit 1
}

try {
    python -c "import tensorflow as tf; print('tensorflow: ' + tf.__version__)"
    Write-Host "tensorflow: OK" -ForegroundColor Green
}
catch {
    Write-Host "Error importing tensorflow" -ForegroundColor Red
    Pause
    exit 1
}

Write-Host "`n===============================================" -ForegroundColor Green
Write-Host "All dependencies installed successfully!" -ForegroundColor Green
Write-Host "===============================================" -ForegroundColor Green

Write-Host "`nNext steps:" -ForegroundColor Cyan
Write-Host "1. Run 'python main.py' to test basic functionality"
Write-Host "2. Run 'python train.py' to train the model" 
Write-Host "3. Run 'python cli_interface.py predict --mode webcam' for real-time tracking"

Pause