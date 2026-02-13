"""
Script to download the exercise recognition dataset from Kaggle using API
"""
import os
from kaggle.api.kaggle_api_extended import KaggleApi

def download_exercise_dataset():
    # Initialize the Kaggle API
    api = KaggleApi()
    
    # Authenticate using the credentials in kaggle.json
    try:
        api.authenticate()
        print("Authentication successful!")
    except Exception as e:
        print(f"Authentication failed: {e}")
        print("Make sure your kaggle.json file is properly configured in ~/.kaggle/")
        return False
    
    # Define the dataset name
    dataset_name = "muhannadtuameh/exercise-recognition"
    
    # Create a directory for the dataset
    dataset_dir = "exercise_dataset"
    os.makedirs(dataset_dir, exist_ok=True)
    
    print(f"Downloading dataset: {dataset_name}")
    print(f"Download location: {dataset_dir}")
    
    try:
        # Download the dataset
        api.dataset_download_files(dataset_name, path=dataset_dir, unzip=True)
        print("Dataset downloaded successfully!")
        
        # List the downloaded files
        print("\nDownloaded files:")
        for root, dirs, files in os.walk(dataset_dir):
            for file in files:
                print(f"  {os.path.join(root, file)}")
        
        return True
    except Exception as e:
        print(f"Error downloading dataset: {e}")
        return False

if __name__ == "__main__":
    success = download_exercise_dataset()
    if success:
        print("\nDataset download completed successfully!")
        print("Now you can run the training script with the real dataset.")
    else:
        print("\nDataset download failed.")