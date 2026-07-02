#!/usr/bin/env python3
"""
Extract Features from nuScenes for SOTIF Analysis
Extracts vehicle telemetry and scenario features for Paper 2
"""

import os
import sys
import numpy as np
import pandas as pd
from pathlib import Path
from tqdm import tqdm
import pickle

PROJECT_ROOT = Path(__file__).resolve().parent.parent

from nuscenes.nuscenes import NuScenes
from nuscenes.utils.data_classes import Box
from pyquaternion import Quaternion

# Configuration (override version via NUSCENES_VERSION=v1.0-trainval)
DATAROOT = PROJECT_ROOT / 'data/nuscenes'
VERSION = os.environ.get('NUSCENES_VERSION', 'v1.0-mini')
OUTPUT_DIR = PROJECT_ROOT / 'data/processed'
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

class NuScenesFeatureExtractor:
    """Extract SOTIF-relevant features from nuScenes dataset"""
    
    def __init__(self, dataroot, version):
        print(f"Loading nuScenes {version}...")
        self.nusc = NuScenes(version=version, dataroot=str(dataroot), verbose=False)
        print(f"✓ Loaded {len(self.nusc.scene)} scenes")
        self.scene_context = {
            scene['token']: self._parse_scene_context(scene['description'])
            for scene in self.nusc.scene
        }

    @staticmethod
    def _parse_scene_context(description):
        """Derive ODD/context flags from nuScenes scene descriptions."""
        desc = description.lower()
        return {
            'is_night': int('night' in desc),
            'has_rain': int('rain' in desc),
            'has_jaywalker': int('jaywalker' in desc),
            'has_difficult_lighting': int('difficult lighting' in desc or 'low visibility' in desc),
            'has_construction': int('construction' in desc),
            'high_pedestrian_activity': int('many peds' in desc or desc.count('ped') >= 2),
            'scene_description': description,
        }
        
    def calculate_velocity(self, current_pose, prev_pose, dt):
        """Calculate velocity from pose difference"""
        if prev_pose is None or dt == 0:
            return 0.0
        
        dx = current_pose['translation'][0] - prev_pose['translation'][0]
        dy = current_pose['translation'][1] - prev_pose['translation'][1]
        distance = np.sqrt(dx**2 + dy**2)
        return distance / dt
    
    def calculate_acceleration(self, current_vel, prev_vel, dt):
        """Calculate acceleration from velocity difference"""
        if prev_vel is None or dt == 0:
            return 0.0
        return (current_vel - prev_vel) / dt
    
    def extract_scene_features(self, scene_token):
        """Extract features from a single scene"""
        scene = self.nusc.get('scene', scene_token)
        
        features = []
        sample_token = scene['first_sample_token']
        
        prev_ego_pose = None
        prev_timestamp = None
        prev_velocity = None
        prev_acceleration = None
        scene_context = self.scene_context[scene_token]
        
        while sample_token:
            sample = self.nusc.get('sample', sample_token)
            
            # Get ego pose from LIDAR_TOP (most reliable)
            lidar_data = self.nusc.get('sample_data', sample['data']['LIDAR_TOP'])
            ego_pose = self.nusc.get('ego_pose', lidar_data['ego_pose_token'])
            timestamp = sample['timestamp'] / 1e6  # Convert to seconds
            
            # Calculate time delta
            dt = timestamp - prev_timestamp if prev_timestamp else 0.0
            
            # Calculate velocity
            velocity = self.calculate_velocity(ego_pose, prev_ego_pose, dt)
            
            # Calculate acceleration
            acceleration = self.calculate_acceleration(velocity, prev_velocity, dt)
            jerk = self.calculate_acceleration(acceleration, prev_acceleration, dt) if prev_acceleration is not None else 0.0
            
            # Get rotation (yaw angle)
            rotation = Quaternion(ego_pose['rotation'])
            yaw = rotation.yaw_pitch_roll[0]
            
            # Count nearby objects
            num_annotations = len(sample['anns'])
            
            # Extract annotation details
            nearby_vehicles = 0
            nearby_pedestrians = 0
            min_distance_to_object = float('inf')
            
            for ann_token in sample['anns']:
                ann = self.nusc.get('sample_annotation', ann_token)
                category = ann['category_name']
                
                if 'vehicle' in category.lower():
                    nearby_vehicles += 1
                elif 'pedestrian' in category.lower() or 'human' in category.lower():
                    nearby_pedestrians += 1
                
                # Calculate distance to object
                obj_pos = np.array(ann['translation'][:2])
                ego_pos = np.array(ego_pose['translation'][:2])
                distance = np.linalg.norm(obj_pos - ego_pos)
                min_distance_to_object = min(min_distance_to_object, distance)
            
            if min_distance_to_object == float('inf'):
                min_distance_to_object = 100.0  # Default if no objects
            
            # Create feature vector (32 features as per paper)
            feature_dict = {
                # Temporal features
                'timestamp': timestamp,
                'velocity': velocity,
                'acceleration': acceleration,
                'jerk': jerk,
                
                # Position features
                'x': ego_pose['translation'][0],
                'y': ego_pose['translation'][1],
                'z': ego_pose['translation'][2],
                'yaw': yaw,
                
                # Scene complexity
                'num_objects': num_annotations,
                'num_vehicles': nearby_vehicles,
                'num_pedestrians': nearby_pedestrians,
                'min_distance_to_object': min_distance_to_object,
                
                # Additional features (placeholders - customize based on your needs)
                'speed_limit_diff': 0.0,  # Would need map data
                'lane_offset': 0.0,  # Would need lane detection
                'time_of_day': timestamp % 86400,
                'is_night': scene_context['is_night'],
                'has_rain': scene_context['has_rain'],
                'has_jaywalker': scene_context['has_jaywalker'],
                'has_difficult_lighting': scene_context['has_difficult_lighting'],
                'has_construction': scene_context['has_construction'],
                'high_pedestrian_activity': scene_context['high_pedestrian_activity'],
                'scene_description': scene_context['scene_description'],
                
                # Metadata
                'scene_name': scene['name'],
                'scene_token': scene_token,
                'sample_token': sample_token,
            }
            
            features.append(feature_dict)
            
            # Update previous values
            prev_ego_pose = ego_pose
            prev_timestamp = timestamp
            prev_velocity = velocity
            prev_acceleration = acceleration
            
            # Move to next sample
            sample_token = sample['next'] if sample['next'] else None
        
        return features
    
    def label_sotif_scenario(self, features_df):
        """
        Label scenarios according to SOTIF categories:
        - nominal: Normal driving
        - known_unsafe: Known dangerous situations
        - unknown_safe: Unusual but safe situations
        - unknown_unsafe: Edge cases that are potentially dangerous
        """
        labels = []
        
        for idx, row in features_df.iterrows():
            # Simple heuristic labeling (customize based on your SOTIF criteria)
            
            # Known unsafe: High speed + close objects
            if row['velocity'] > 15 and row['min_distance_to_object'] < 5:
                label = 'known_unsafe'
            
            # Unknown unsafe: Unusual combinations (edge cases)
            elif (row['acceleration'] > 3 and row['num_objects'] > 10) or \
                 (row['velocity'] > 20 and row['num_pedestrians'] > 5):
                label = 'unknown_unsafe'
            
            # Unknown safe: Unusual but controlled situations
            elif row['num_objects'] > 15 or row['velocity'] > 25:
                label = 'unknown_safe'
            
            # Nominal: Normal driving
            else:
                label = 'nominal'
            
            labels.append(label)
        
        return labels
    
    def extract_all_features(self):
        """Extract features from all scenes"""
        all_features = []
        
        print(f"\nExtracting features from {len(self.nusc.scene)} scenes...")
        
        for scene in tqdm(self.nusc.scene):
            scene_features = self.extract_scene_features(scene['token'])
            all_features.extend(scene_features)
        
        # Convert to DataFrame
        df = pd.DataFrame(all_features)
        
        print(f"\n✓ Extracted {len(df)} samples")
        print(f"  Features: {df.shape[1]} columns")
        
        # Label SOTIF scenarios
        print("\nLabeling SOTIF scenarios...")
        df['sotif_label'] = self.label_sotif_scenario(df)
        
        # Print label distribution
        label_counts = df['sotif_label'].value_counts()
        print("\nSOTIF Label Distribution:")
        for label, count in label_counts.items():
            percentage = 100 * count / len(df)
            print(f"  {label}: {count} ({percentage:.1f}%)")
        
        return df

def main():
    """Main execution"""
    print("=" * 80)
    print("nuScenes Feature Extraction for SOTIF Analysis")
    print("=" * 80)
    
    # Extract features
    extractor = NuScenesFeatureExtractor(DATAROOT, VERSION)
    features_df = extractor.extract_all_features()
    
    # Save to CSV
    csv_path = OUTPUT_DIR / 'nuscenes_features.csv'
    features_df.to_csv(csv_path, index=False)
    print(f"\n✓ Saved features to: {csv_path}")
    
    # Save to pickle (for faster loading)
    pkl_path = OUTPUT_DIR / 'nuscenes_features.pkl'
    features_df.to_pickle(pkl_path)
    print(f"✓ Saved features to: {pkl_path}")
    
    # Print summary statistics
    print("\n" + "=" * 80)
    print("Feature Statistics")
    print("=" * 80)
    
    numeric_cols = ['velocity', 'acceleration', 'num_objects', 'min_distance_to_object']
    print(features_df[numeric_cols].describe())
    
    print("\n" + "=" * 80)
    print("✅ Feature extraction completed!")
    print("=" * 80)
    
    print(f"\nNext steps:")
    print(f"  1. Review features: pandas.read_csv('{csv_path}')")
    print(f"  2. Train VAE: python vae_anomaly_detector.py --data {csv_path}")
    print(f"  3. Analyze results")

if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        print(f"\n✗ Error: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
