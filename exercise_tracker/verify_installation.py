"""
Verification script to check if all dependencies are properly installed
for the Exercise Tracking ML Model
"""
import sys
import subprocess

def check_package_installed(package_name, import_name=None):
    """
    Check if a package is installed and can be imported
    """
    if import_name is None:
        import_name = package_name
        
    try:
        # Try to import the package
        __import__(import_name)
        print(f"✓ {package_name} - OK")
        return True
    except ImportError:
        print(f"✗ {package_name} - NOT INSTALLED")
        return False

def main():
    print("Exercise Tracking ML Model - Dependency Verification")
    print("=" * 55)
    
    print("\nChecking required packages...")
    
    required_packages = [
        ("numpy", "numpy"),
        ("pandas", "pandas"), 
        ("sklearn", "sklearn"),  # scikit-learn
        ("matplotlib", "matplotlib"),
        ("seaborn", "seaborn"),
        ("tensorflow", "tensorflow"),
        ("cv2", "cv2"),  # opencv-python
        ("mediapipe", "mediapipe"),
    ]
    
    optional_packages = [
        ("pytest", "pytest"),
        ("jupyter", "jupyter"),
    ]
    
    print("\nRequired packages:")
    required_success = 0
    for pkg, imp in required_packages:
        if check_package_installed(pkg, imp):
            required_success += 1
    
    print(f"\nOptional packages:")
    optional_success = 0
    for pkg, imp in optional_packages:
        if check_package_installed(pkg, imp):
            optional_success += 1
    
    print(f"\nResults:")
    print(f"Required packages: {required_success}/{len(required_packages)}")
    print(f"Optional packages: {optional_success}/{len(optional_packages)}")
    
    if required_success == len(required_packages):
        print("\n✓ All required packages are installed!")
        print("You can now run the exercise tracking model.")
        
        print("\nNext steps:")
        print("1. Run 'python main.py' to test basic functionality")
        print("2. Run 'python train.py' to train the model")
        print("3. Run 'python cli_interface.py predict --mode webcam' for real-time tracking")
    else:
        print(f"\n✗ Missing {len(required_packages) - required_success} required packages!")
        print("Please run 'pip install -r requirements.txt' to install missing packages.")
    
    # Check Python version
    major, minor, patch = sys.version_info[:3]
    print(f"\nPython version: {major}.{minor}.{patch}")
    if major < 3 or (major == 3 and minor < 7):
        print("⚠️  Python 3.7+ is recommended")
    else:
        print("✓ Python version is compatible")

if __name__ == "__main__":
    main()