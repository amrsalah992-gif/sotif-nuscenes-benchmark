#!/usr/bin/env python3
"""
Test nuScenes Installation
Verify nuScenes dataset is properly installed and accessible
"""

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent

try:
    from nuscenes.nuscenes import NuScenes
    from nuscenes.utils.data_classes import Box
    import numpy as np
    print("✓ nuScenes devkit imported successfully")
except ImportError as e:
    print(f"✗ Failed to import nuScenes: {e}")
    print("  Run: pip install nuscenes-devkit")
    sys.exit(1)

# Configuration
DATAROOT = PROJECT_ROOT / 'data/nuscenes'
VERSION = 'v1.0-mini'

def test_nuscenes():
    """Test nuScenes dataset loading"""
    
    print("\n" + "=" * 80)
    print("Testing nuScenes Mini Dataset")
    print("=" * 80)
    
    # Check if data exists
    data_path = Path(DATAROOT)
    if not data_path.exists():
        print(f"\n✗ Data directory not found: {DATAROOT}")
        print(f"\n  Run: python download_nuscenes.py")
        return False
    
    version_path = data_path / VERSION
    if not version_path.exists():
        print(f"\n✗ Version directory not found: {version_path}")
        print(f"\n  Available versions in {data_path}:")
        for item in data_path.iterdir():
            if item.is_dir():
                print(f"    - {item.name}")
        return False
    
    print(f"\n✓ Data directory found: {DATAROOT}")
    
    # Load nuScenes
    print(f"\nLoading nuScenes {VERSION}...")
    try:
        nusc = NuScenes(version=VERSION, dataroot=DATAROOT, verbose=True)
        print(f"✓ nuScenes loaded successfully!")
    except Exception as e:
        print(f"\n✗ Failed to load nuScenes: {e}")
        return False
    
    # Print dataset statistics
    print("\n" + "=" * 80)
    print("Dataset Statistics")
    print("=" * 80)
    
    print(f"Scenes: {len(nusc.scene)}")
    print(f"Samples: {len(nusc.sample)}")
    print(f"Sample annotations: {len(nusc.sample_annotation)}")
    print(f"Instances: {len(nusc.instance)}")
    print(f"Categories: {len(nusc.category)}")
    print(f"Attributes: {len(nusc.attribute)}")
    print(f"Maps: {len(nusc.map)}")
    
    # List categories
    print("\n" + "=" * 80)
    print("Object Categories")
    print("=" * 80)
    for cat in nusc.category:
        print(f"  - {cat['name']}")
    
    # Show first scene info
    print("\n" + "=" * 80)
    print("First Scene Details")
    print("=" * 80)
    
    first_scene = nusc.scene[0]
    print(f"Scene name: {first_scene['name']}")
    print(f"Description: {first_scene['description']}")
    print(f"Number of samples: {first_scene['nbr_samples']}")
    
    # Get first sample
    first_sample_token = first_scene['first_sample_token']
    sample = nusc.get('sample', first_sample_token)
    
    print(f"\nFirst sample:")
    print(f"  Timestamp: {sample['timestamp']}")
    print(f"  Scene: {sample['scene_token'][:8]}...")
    print(f"  Sensors: {list(sample['data'].keys())}")
    
    # Get ego pose
    sample_data = nusc.get('sample_data', sample['data']['LIDAR_TOP'])
    ego_pose = nusc.get('ego_pose', sample_data['ego_pose_token'])
    
    print(f"\nEgo vehicle pose:")
    print(f"  Translation: {ego_pose['translation']}")
    print(f"  Rotation: {ego_pose['rotation']}")
    
    # Count annotations
    print(f"\nAnnotations in first sample: {len(sample['anns'])}")
    
    print("\n" + "=" * 80)
    print("✅ nuScenes test completed successfully!")
    print("=" * 80)
    
    print(f"\nYou can now:")
    print(f"  1. Explore the data: nusc.list_scenes()")
    print(f"  2. Extract features: python extract_nuscenes_features.py")
    print(f"  3. Train VAE: python vae_anomaly_detector.py")
    
    return True

if __name__ == "__main__":
    try:
        success = test_nuscenes()
        sys.exit(0 if success else 1)
    except Exception as e:
        print(f"\n✗ Error: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
