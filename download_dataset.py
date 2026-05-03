"""
download_dataset.py — Automated Dataset Fetcher
===============================================
Downloads the famous "TrashNet" dataset from a stable public mirror
(Hugging Face) without requiring any API keys or authentication.

It extracts the images and moves them into our `raw_data/` folder,
ready to be processed by `prepare_dataset.py`.

Usage:
    python download_dataset.py
"""

import os
import shutil
import tarfile
import urllib.request
import zipfile
from pathlib import Path

# The trusted Hugging Face mirror for the TrashNet dataset (42 MB)
TRASHNET_URL = "https://huggingface.co/datasets/garythung/trashnet/resolve/main/dataset-resized.zip"
ZIP_PATH = "dataset_temp.zip"
RAW_DATA_DIR = Path("raw_data")


def download_with_progress(url, filename):
    """Download a file with a simple percentage progress bar."""
    print(f"🌍 Downloading dataset from: {url}")
    
    def report_hook(count, block_size, total_size):
        if total_size > 0:
            percent = int(count * block_size * 100 / total_size)
            print(f"\rDownloading... {min(percent, 100)}%", end="")
            
    urllib.request.urlretrieve(url, filename, reporthook=report_hook)
    print("\n✅ Download complete.\n")


def extract_and_organise(zip_filename):
    """Extracts the TrashNet zip and moves the class folders to raw_data/."""
    print(f"📦 Extracting {zip_filename}...")
    
    with zipfile.ZipFile(zip_filename, "r") as zip_ref:
        zip_ref.extractall("temp_extract")
        
    print("🧹 Organising folders into raw_data/...")
    
    # TrashNet structure is usually: temp_extract/dataset-resized/<classes>
    extracted_root = Path("temp_extract") / "dataset-resized"
    
    # Create the target raw_data directory
    RAW_DATA_DIR.mkdir(exist_ok=True)
    
    # Mapping TrashNet classes to our project's 5 core classes to keep it simple
    # TrashNet has: glass, paper, cardboard, plastic, metal, trash
    class_mapping = {
        "glass": "Glass",
        "metal": "Metal",
        "plastic": "Plastic",
        "paper": "Paper",
        "cardboard": "Paper",  # Merge cardboard into Paper
        "trash": "Organic",    # Use generic trash as Organic for the demo
    }
    
    for folder in extracted_root.iterdir():
        if folder.is_dir() and folder.name in class_mapping:
            target_cls = class_mapping[folder.name]
            target_dir = RAW_DATA_DIR / target_cls
            target_dir.mkdir(exist_ok=True)
            
            # Move all images
            for img_file in folder.iterdir():
                if img_file.is_file() and img_file.suffix.lower() in [".jpg", ".jpeg", ".png"]:
                    # Handle name collisions if merging folders (like cardboard -> Paper)
                    new_filename = f"{folder.name}_{img_file.name}"
                    shutil.move(str(img_file), str(target_dir / new_filename))
                    
    # Clean up temporary files
    shutil.rmtree("temp_extract")
    os.remove(zip_filename)
    
    # Print summary
    print(f"\n✅ All files moved to {RAW_DATA_DIR.resolve()}")
    for cls_dir in RAW_DATA_DIR.iterdir():
        if cls_dir.is_dir():
            count = len(list(cls_dir.glob("*.[jp][pn]*")))
            print(f"   • {cls_dir.name}: {count} images")


def main():
    if RAW_DATA_DIR.exists() and any(RAW_DATA_DIR.iterdir()):
        print("⚠️  Data already exists in raw_data/. Skipping download.")
        print("   If you want to re-download, delete the raw_data/ folder first.")
        return

    try:
        download_with_progress(TRASHNET_URL, ZIP_PATH)
        extract_and_organise(ZIP_PATH)
        
        print("\n" + "═"*50)
        print("🎉 STARTER DATASET READY!")
        print("═"*50)
        print("Next steps:")
        print("  1. python prepare_dataset.py --source ./raw_data --output ./dataset")
        print("  2. python train_model.py")
        
    except Exception as e:
        print(f"\n[ERROR] An error occurred: {e}")
        # Clean up partial downloads
        if os.path.exists(ZIP_PATH):
            os.remove(ZIP_PATH)
        if os.path.exists("temp_extract"):
            shutil.rmtree("temp_extract")


if __name__ == "__main__":
    main()
