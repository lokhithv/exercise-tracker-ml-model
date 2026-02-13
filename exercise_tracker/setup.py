"""
Setup script for Exercise Tracking ML Model
Installs all necessary dependencies for the exercise tracking system
"""
import subprocess
import sys
import platform
from pathlib import Path

def install_package(package):
    """
    Install a Python package using pip
    """
    try:
        subprocess.check_call([sys.executable, "-m", "pip", "install", package])
        print(f"✓ Successfully installed {package}")
        return True
    except subprocess.CalledProcessError:
        print(f"✗ Failed to install {package}")
        return False

def check_python_version():
    """
    Check if Python version meets requirements
    """
    major, minor, *_ = sys.version_info
    if major < 3 or (major == 3 and minor < 7):
        print(f"✗ Python 3.7 or higher is required. Current version: {major}.{minor}")
        return False
    else:
        print(f"✓ Python version {major}.{minor} is compatible")
        return True

def install_dependencies():
    """
    Install all required dependencies
    """
    print("Exercise Tracking ML Model - Dependency Installation")
    print("=" * 55)
    
    # Check Python version
    if not check_python_version():
        return False
    
    print(f"Platform: {platform.system()} {platform.release()}")
    print()
    
    # Define the packages to install
    required_packages = [
        "numpy>=1.21.0",
        "pandas>=1.3.0", 
        "scikit-learn>=1.0.0",
        "matplotlib>=3.4.2",
        "seaborn>=0.11.1",
        "tensorflow>=2.8.0",
        "opencv-python>=4.5.3.56",
        "mediapipe>=0.8.10",
        "pytest>=6.2.4",
        "jupyter>=1.0.0"
    ]
    
    print("Installing required packages...")
    print()
    
    success_count = 0
    total_count = len(required_packages)
    
    for package in required_packages:
        if install_package(package):
            success_count += 1
        print()
    
    print("=" * 55)
    print(f"Installation completed: {success_count}/{total_count} packages installed successfully")
    
    if success_count == total_count:
        print("✓ All dependencies installed successfully!")
        print()
        print("Next steps:")
        print("1. Run 'python main.py' to test the basic functionality")
        print("2. Run 'python train.py' to train the exercise tracking model")
        print("3. Run 'python cli_interface.py predict --mode webcam' for real-time tracking")
        return True
    else:
        print("✗ Some packages failed to install. Please install them manually.")
        return False

def verify_installation():
    """
    Verify that the critical packages can be imported
    """
    print("\nVerifying installations...")
    
    critical_imports = [
        ("numpy", "np"),
        ("pandas", "pd"),
        ("cv2", "cv2"), 
        ("sklearn", "sklearn"),
        ("tensorflow", "tf"),
        ("mediapipe", "mp"),
        ("matplotlib", "plt")
    ]
    
    failed_imports = []
    
    for package, alias in critical_imports:
        try:
            if package == "matplotlib":
                import matplotlib
                import matplotlib.pyplot as plt
            elif package == "tensorflow":
                import tensorflow as tf
            elif package == "mediapipe":
                import mediapipe as mp
            else:
                exec(f"import {package} as {alias}")
            print(f"✓ {package} imported successfully")
        except ImportError as e:
            print(f"✗ Failed to import {package}: {e}")
            failed_imports.append(package)
    
    if not failed_imports:
        print("\n✓ All critical packages verified successfully!")
        return True
    else:
        print(f"\n✗ Failed to import: {', '.join(failed_imports)}")
        return False

def main():
    """
    Main function to run the setup
    """
    success = install_dependencies()
    if success:
        verify_installation()
    
    print("\nSetup process completed.")

if __name__ == "__main__":
    main()