"""
Script to download the exercise recognition dataset from Kaggle
"""
import os
import subprocess
import sys

def download_kaggle_dataset():
    """
    Download the exercise recognition dataset from Kaggle
    """
    dataset_url = "muhannadtuameh/exercise-recognition"
    
    # Check if kaggle.json exists in the appropriate location
    kaggle_config_dir = os.path.expanduser("~/.kaggle")
    kaggle_json_path = os.path.join(kaggle_config_dir, "kaggle.json")
    
    if not os.path.exists(kaggle_json_path):
        print("Kaggle API credentials not found!")
        print("Please follow these steps to set up Kaggle API:")
        print("1. Go to https://www.kaggle.com/account")
        print("2. Click on 'Account' tab")
        print("3. Scroll down to 'API' section")
        print("4. Click on 'Create New API Token'")
        print("5. Download kaggle.json and place it in ~/.kaggle/kaggle.json")
        print("6. Make sure to set appropriate permissions on the file")
        return False
    
    # Create dataset directory if it doesn't exist
    dataset_dir = os.path.join(os.getcwd(), "exercise_dataset")
    os.makedirs(dataset_dir, exist_ok=True)
    
    print(f"Downloading dataset to {dataset_dir}")
    
    try:
        # Change to dataset directory and download
        os.chdir(dataset_dir)
        result = subprocess.run([
            "kaggle", "datasets", "download", "-d", dataset_url
        ], check=True, capture_output=True, text=True)
        
        print("Dataset downloaded successfully!")
        print(result.stdout)
        
        # Unzip the dataset
        import zipfile
        zip_files = [f for f in os.listdir('.') if f.endswith('.zip')]
        for zip_file in zip_files:
            print(f"Unzipping {zip_file}...")
            with zipfile.ZipFile(zip_file, 'r') as zip_ref:
                zip_ref.extractall('.')
            print(f"Successfully extracted {zip_file}")
        
        print("Dataset download and extraction completed!")
        return True
        
    except subprocess.CalledProcessError as e:
        print(f"Error downloading dataset: {e}")
        print(e.stderr)
        return False
    except Exception as e:
        print(f"Unexpected error: {e}")
        return False

if __name__ == "__main__":
    download_kaggle_dataset()