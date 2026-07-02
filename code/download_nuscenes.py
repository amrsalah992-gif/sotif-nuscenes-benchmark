#!/usr/bin/env python3
"""
Download nuScenes Mini Dataset
Automated downloader for nuScenes v1.0-mini dataset (10GB)
"""

import os
import urllib.request
import tarfile
import ssl
from pathlib import Path

# Handle SSL certificate issues
ssl._create_default_https_context = ssl._create_unverified_context

# Configuration
NUSCENES_VERSION = "v1.0-mini"
DATA_DIR = Path(__file__).resolve().parent.parent / "data/nuscenes"
DOWNLOAD_DIR = DATA_DIR / "downloads"
EXTRACT_DIR = DATA_DIR / NUSCENES_VERSION

# Create directories
DOWNLOAD_DIR.mkdir(parents=True, exist_ok=True)
EXTRACT_DIR.mkdir(parents=True, exist_ok=True)

# nuScenes mini download URLs (official)
# Note: metadata is included in the main archive
FILES = {
    "v1.0-mini.tgz": "https://d36yt3mvayqw5m.cloudfront.net/public/v1.0/v1.0-mini.tgz",
}

def download_file(url, filename):
    """Download file with progress bar"""
    filepath = DOWNLOAD_DIR / filename
    
    if filepath.exists():
        print(f"✓ {filename} already downloaded")
        return filepath
    
    print(f"Downloading {filename}...")
    print(f"  URL: {url}")
    print(f"  Destination: {filepath}")
    
    def progress_hook(count, block_size, total_size):
        percent = int(count * block_size * 100 / total_size)
        mb_downloaded = count * block_size / (1024 * 1024)
        mb_total = total_size / (1024 * 1024)
        print(f"\r  Progress: {percent}% ({mb_downloaded:.1f} MB / {mb_total:.1f} MB)", end='')
    
    try:
        urllib.request.urlretrieve(url, filepath, reporthook=progress_hook)
        print(f"\n✓ Downloaded {filename}")
        return filepath
    except Exception as e:
        print(f"\n✗ Error downloading {filename}: {e}")
        return None

def extract_archive(filepath):
    """Extract tar.gz file"""
    print(f"\nExtracting {filepath.name}...")
    
    try:
        with tarfile.open(filepath, 'r:gz') as tar:
            tar.extractall(path=DATA_DIR)
        print(f"✓ Extracted {filepath.name}")
        return True
    except Exception as e:
        print(f"✗ Error extracting {filepath.name}: {e}")
        return False

def main():
    print("=" * 80)
    print("nuScenes Mini Dataset Downloader")
    print("=" * 80)
    print(f"\nDataset version: {NUSCENES_VERSION}")
    print(f"Download location: {DATA_DIR}")
    print(f"\nTotal download size: ~10 GB")
    print(f"Estimated time: 10-30 minutes (depending on internet speed)")
    print("\n" + "=" * 80)
    
    # Download files
    downloaded_files = []
    for filename, url in FILES.items():
        filepath = download_file(url, filename)
        if filepath:
            downloaded_files.append(filepath)
    
    if len(downloaded_files) != len(FILES):
        print("\n✗ Some files failed to download")
        return False
    
    print("\n" + "=" * 80)
    print("Extracting archives...")
    print("=" * 80)
    
    # Extract files
    for filepath in downloaded_files:
        if not extract_archive(filepath):
            print(f"\n✗ Failed to extract {filepath.name}")
            return False
    
    # Verify installation
    print("\n" + "=" * 80)
    print("Verifying installation...")
    print("=" * 80)
    
    expected_files = [
        DATA_DIR / "v1.0-mini",
        DATA_DIR / "samples",
        DATA_DIR / "sweeps",
    ]
    
    all_exist = True
    for path in expected_files:
        if path.exists():
            if path.is_dir():
                count = len(list(path.iterdir()))
                print(f"✓ {path.name}/ ({count} items)")
            else:
                print(f"✓ {path.name}")
        else:
            print(f"✗ {path.name} not found")
            all_exist = False
    
    if all_exist:
        print("\n" + "=" * 80)
        print("✅ nuScenes mini successfully downloaded and extracted!")
        print("=" * 80)
        print(f"\nDataset location: {DATA_DIR}")
        print(f"\nNext steps:")
        print(f"  1. Run: python test_nuscenes.py")
        print(f"  2. Run: python extract_nuscenes_features.py")
        print(f"  3. Train VAE on extracted features")
        return True
    else:
        print("\n✗ Installation verification failed")
        return False

if __name__ == "__main__":
    try:
        success = main()
        exit(0 if success else 1)
    except KeyboardInterrupt:
        print("\n\n⚠️  Download cancelled by user")
        exit(1)
    except Exception as e:
        print(f"\n✗ Unexpected error: {e}")
        exit(1)
