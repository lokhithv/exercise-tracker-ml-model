"""
Script to help set up the Kaggle exercise recognition dataset
This script will guide you through the process of downloading and preparing the dataset
"""

import os
import subprocess
import sys
import requests
from pathlib import Path

def setup_kaggle_credentials():
    """
    Guide the user through setting up Kaggle API credentials
    """
    print("="*60)
    print("Setting up Kaggle API Credentials")
    print("="*60)
    print()
    print("To download the exercise recognition dataset from Kaggle, you need to:")
    print()
    print("1. Go to https://www.kaggle.com/account")
    print("2. Click on 'Account' tab")
    print("3. Scroll down to 'API' section")
    print("4. Click on 'Create New API Token'")
    print("5. Download kaggle.json file")
    print("6. Place it in the following directory:")
    print(f"   {os.path.expanduser('~/.kaggle/kaggle.json')}")
    print("7. Make sure to set appropriate permissions on the file (chmod 600 on Linux/Mac)")
    print()
    print("On Windows, you may need to:")
    print("- Right-click on kaggle.json")
    print("- Select 'Properties'")
    print("- Go to 'Security' tab")
    print("- Restrict permissions so only you can read/write")
    print()

def create_dataset_structure():
    """
    Create the expected directory structure for the exercise dataset
    """
    print("Creating dataset directory structure...")
    
    dataset_dir = Path("exercise_dataset")
    dataset_dir.mkdir(exist_ok=True)
    
    # Create subdirectories for each exercise type
    exercise_types = [
        'push_up',      # Push-ups
        'pull_up',      # Pull-ups  
        'squat',        # Squats
        'sit_up',       # Sit-ups
        'jumping_jacks', # Jumping jacks
        'lunges',       # Lunges
        'plank'         # Planks
    ]
    
    for exercise in exercise_types:
        (dataset_dir / exercise).mkdir(exist_ok=True)
        print(f"Created directory: {dataset_dir / exercise}")
    
    print(f"\nDataset structure created in '{dataset_dir}'")
    print("Next, you'll need to put your exercise video files in the appropriate folders.")
    print()
    print("Example structure:")
    print(f"  {dataset_dir}/")
    for exercise in exercise_types:
        print(f"    ├── {exercise}/")
        print(f"    │   ├── {exercise}_1.mp4")
        print(f"    │   ├── {exercise}_2.avi")
        print(f"    │   └── ...")
    print()

def download_kaggle_dataset():
    """
    Attempt to download the dataset using Kaggle API if credentials are available
    """
    try:
        # Check if kaggle.json exists
        kaggle_config_dir = os.path.expanduser("~/.kaggle")
        kaggle_json_path = os.path.join(kaggle_config_dir, "kaggle.json")
        
        if not os.path.exists(kaggle_json_path):
            print("Kaggle API credentials not found!")
            setup_kaggle_credentials()
            return False
        
        # Test if kaggle command is available
        result = subprocess.run(["kaggle", "--version"], capture_output=True, text=True)
        if result.returncode != 0:
            print("Kaggle CLI not found or not working properly.")
            print("Make sure you have installed kaggle using: pip install kaggle")
            return False
        
        print("Kaggle API is available. Attempting to download dataset...")
        
        # Create dataset directory
        dataset_dir = Path("exercise_dataset")
        dataset_dir.mkdir(exist_ok=True)
        
        # Download the dataset
        print("Downloading exercise recognition dataset from Kaggle...")
        download_cmd = [
            "kaggle", "datasets", "download", 
            "-d", "muhannadtuameh/exercise-recognition",
            "-p", str(dataset_dir)
        ]
        
        result = subprocess.run(download_cmd, capture_output=True, text=True)
        
        if result.returncode == 0:
            print("Dataset downloaded successfully!")
            print(result.stdout)
            
            # Unzip the dataset
            import zipfile
            zip_path = dataset_dir / "muhannadtuameh_exercise-recognition.zip"
            if zip_path.exists():
                print("Extracting dataset...")
                with zipfile.ZipFile(zip_path, 'r') as zip_ref:
                    zip_ref.extractall(dataset_dir)
                print("Dataset extracted successfully!")
                
                # Remove the zip file after extraction
                zip_path.unlink()
                print("Downloaded zip file removed.")
                
                return True
            else:
                # Look for any zip files in the directory
                zip_files = list(dataset_dir.glob("*.zip"))
                if zip_files:
                    for zip_file in zip_files:
                        print(f"Extracting {zip_file.name}...")
                        with zipfile.ZipFile(zip_file, 'r') as zip_ref:
                            zip_ref.extractall(dataset_dir)
                        print(f"Extracted {zip_file.name} successfully!")
                        zip_file.unlink()  # Remove zip file after extraction
                    return True
                else:
                    print("No zip files found in the download directory.")
                    return True
        else:
            print("Error downloading dataset:")
            print(result.stderr)
            return False
            
    except FileNotFoundError:
        print("Kaggle CLI is not installed or not in PATH.")
        print("Install it using: pip install kaggle")
        return False
    except Exception as e:
        print(f"An error occurred while trying to download the dataset: {e}")
        return False

def main():
    print("Exercise Recognition Dataset Setup")
    print("="*40)
    print()
    
    print("Option 1: Automatic download (requires Kaggle API setup)")
    print("Option 2: Manual setup instructions")
    print()
    
    choice = input("Choose option (1 or 2): ").strip()
    
    if choice == "1":
        success = download_kaggle_dataset()
        if success:
            print("\nDataset download completed successfully!")
            print("You can now run the training script with the real dataset.")
        else:
            print("\nDataset download failed. Please follow manual setup instructions.")
            setup_kaggle_credentials()
    elif choice == "2":
        setup_kaggle_credentials()
        create_dataset_structure()
        print("\nManual setup completed!")
        print("1. Set up your Kaggle credentials as described above")
        print("2. Download the dataset manually from Kaggle if needed")
        print("3. Organize your video files in the created directory structure")
        print("4. Run the training script: python process_real_dataset.py")
    else:
        print("Invalid choice. Please run the script again and select 1 or 2.")

if __name__ == "__main__":
    main()