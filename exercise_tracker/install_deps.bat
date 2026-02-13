@echo off
echo Installing Exercise Tracking ML Model Dependencies
echo =================================================

REM Check if Python is available
python --version >nul 2>&1
if errorlevel 1 (
    echo Error: Python is not installed or not in PATH
    echo Please install Python 3.7 or higher and add it to PATH
    pause
    exit /b 1
)

echo Python version check passed
echo.

REM Upgrade pip
echo Upgrading pip...
python -m pip install --upgrade pip
if errorlevel 1 (
    echo Warning: Failed to upgrade pip, continuing anyway
)

echo.
echo Installing required packages from requirements.txt...
pip install -r requirements.txt

if errorlevel 1 (
    echo Error occurred during installation
    pause
    exit /b 1
)

echo.
echo Installing additional packages...
pip install --upgrade tensorflow opencv-python mediapipe

if errorlevel 1 (
    echo Error occurred during additional package installation
    pause
    exit /b 1
)

echo.
echo Verifying installations...

REM Test importing critical packages
python -c "import numpy; print('numpy:', numpy.__version__)"
if errorlevel 1 (
    echo Error importing numpy
    pause
    exit /b 1
)

python -c "import cv2; print('opencv:', cv2.__version__)"
if errorlevel 1 (
    echo Error importing opencv
    pause
    exit /b 1
)

python -c "import mediapipe; print('mediapipe: OK')"
if errorlevel 1 (
    echo Error importing mediapipe
    pause
    exit /b 1
)

python -c "import tensorflow as tf; print('tensorflow:', tf.__version__)"
if errorlevel 1 (
    echo Error importing tensorflow
    pause
    exit /b 1
)

echo.
echo ================================================
echo All dependencies installed successfully!
echo ================================================
echo.
echo Next steps:
echo 1. Run 'python main.py' to test basic functionality
echo 2. Run 'python train.py' to train the model
echo 3. Run 'python cli_interface.py predict --mode webcam' for real-time tracking
echo.
pause