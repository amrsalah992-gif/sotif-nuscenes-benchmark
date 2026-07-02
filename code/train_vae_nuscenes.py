#!/usr/bin/env python3
"""
Train VAE on nuScenes Dataset
Train the VAE anomaly detector on real nuScenes features
"""

import sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')  # Non-interactive backend
import matplotlib.pyplot as plt
from pathlib import Path

# Configuration
PROJECT_ROOT = Path(__file__).resolve().parent.parent
CODE_DIR = Path(__file__).resolve().parent
DATA_PATH = PROJECT_ROOT / 'data/processed/nuscenes_features.csv'
OUTPUT_DIR = PROJECT_ROOT / 'results'
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Import VAE
sys.path.insert(0, str(CODE_DIR))
from vae_anomaly_detector import VAEAnomalyDetector, IsolationForestBaseline

def load_and_prepare_data(csv_path):
    """Load nuScenes features and prepare for VAE training"""
    print(f"Loading data from {csv_path}...")
    df = pd.read_csv(csv_path)
    
    print(f"✓ Loaded {len(df)} samples")
    print(f"\nSOTIF Label Distribution:")
    print(df['sotif_label'].value_counts())
    
    # Select numeric features for VAE
    feature_columns = [
        'velocity', 'acceleration', 'jerk',
        'x', 'y', 'z', 'yaw',
        'num_objects', 'num_vehicles', 'num_pedestrians',
        'min_distance_to_object', 'speed_limit_diff', 'lane_offset',
        'time_of_day', 'weather_condition'
    ]
    
    X = df[feature_columns].values
    y = df['sotif_label'].values
    
    print(f"\nFeature matrix shape: {X.shape}")
    print(f"Features used: {len(feature_columns)}")
    
    # Normalize features
    from sklearn.preprocessing import StandardScaler
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    
    # Split into nominal (for training) and others (for testing)
    nominal_mask = y == 'nominal'
    unknown_unsafe_mask = y == 'unknown_unsafe'
    
    X_train = X_scaled[nominal_mask]
    X_test_unsafe = X_scaled[unknown_unsafe_mask]
    X_test_all = X_scaled
    
    print(f"\nData split:")
    print(f"  Training (nominal): {len(X_train)} samples")
    print(f"  Test (unknown unsafe): {len(X_test_unsafe)} samples")
    print(f"  Test (all): {len(X_test_all)} samples")
    
    return X_train, X_test_unsafe, X_test_all, y, scaler

def main():
    """Main training and evaluation"""
    print("=" * 80)
    print("Training VAE on nuScenes Dataset for SOTIF Analysis")
    print("=" * 80)
    
    # Load data
    X_train, X_test_unsafe, X_test_all, labels, scaler = load_and_prepare_data(DATA_PATH)
    
    # Train VAE
    print("\n" + "=" * 80)
    print("Training VAE...")
    print("=" * 80)
    
    input_dim = X_train.shape[1]
    vae = VAEAnomalyDetector(
        input_dim=input_dim,
        latent_dim=8,  # Smaller latent for fewer features
        hidden_dims=[32, 16]  # Smaller network
    )
    
    history = vae.train(
        X_train,
        epochs=50,
        batch_size=16,
        validation_split=0.2
    )
    
    # Train baseline
    print("\n" + "=" * 80)
    print("Training Isolation Forest baseline...")
    print("=" * 80)
    
    baseline = IsolationForestBaseline()
    baseline.train(X_train)
    
    # Detect anomalies
    print("\n" + "=" * 80)
    print("Detecting anomalies...")
    print("=" * 80)
    
    vae_scores = vae.detect(X_test_all)
    baseline_scores = baseline.detect(X_test_all)
    
    # Create binary labels (1 = anomaly)
    y_true = np.array([1 if label != 'nominal' else 0 for label in labels])
    
    # Compute metrics
    print("\nVAE Performance:")
    vae_metrics = vae.compute_metrics(y_true, vae_scores)
    for metric, value in vae_metrics.items():
        print(f"  {metric}: {value:.4f}")
    
    print("\nIsolation Forest Performance:")
    baseline_metrics = baseline.compute_metrics(y_true, baseline_scores)
    for metric, value in baseline_metrics.items():
        print(f"  {metric}: {value:.4f}")
    
    # Plot ROC curves
    print("\n" + "=" * 80)
    print("Generating visualizations...")
    print("=" * 80)
    
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    # ROC curve
    vae.plot_roc_curve(y_true, vae_scores, ax=axes[0], label='VAE')
    baseline.plot_roc_curve(y_true, baseline_scores, ax=axes[0], label='Isolation Forest', color='orange')
    axes[0].set_title('ROC Curves: VAE vs Isolation Forest')
    axes[0].legend()
    
    # Anomaly scores distribution
    vae.plot_anomaly_scores(
        vae_scores,
        labels,
        ax=axes[1],
        title='VAE Anomaly Scores by SOTIF Category'
    )
    
    plt.tight_layout()
    plot_path = OUTPUT_DIR / 'vae_nuscenes_results.png'
    plt.savefig(plot_path, dpi=300, bbox_inches='tight')
    print(f"✓ Saved plot to {plot_path}")
    
    # Plot training history
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    epochs = range(1, len(history['loss']) + 1)
    axes[0].plot(epochs, history['loss'], label='Training Loss')
    if 'val_loss' in history:
        axes[0].plot(epochs, history['val_loss'], label='Validation Loss')
    axes[0].set_xlabel('Epoch')
    axes[0].set_ylabel('Loss')
    axes[0].set_title('VAE Training Loss')
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)
    
    # Reconstruction error distribution
    recon_errors = vae.compute_reconstruction_error(X_test_all)
    for label in ['nominal', 'unknown_safe', 'unknown_unsafe']:
        mask = labels == label
        if mask.sum() > 0:
            axes[1].hist(recon_errors[mask], bins=20, alpha=0.5, label=label)
    axes[1].set_xlabel('Reconstruction Error')
    axes[1].set_ylabel('Count')
    axes[1].set_title('Reconstruction Error Distribution')
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    history_path = OUTPUT_DIR / 'vae_training_history.png'
    plt.savefig(history_path, dpi=300, bbox_inches='tight')
    print(f"✓ Saved training history to {history_path}")
    
    # Save model
    model_path = OUTPUT_DIR / 'vae_nuscenes.keras'
    vae.save(str(model_path))
    print(f"✓ Saved model to {model_path}")
    
    # Save results to CSV
    results_df = pd.DataFrame({
        'sotif_label': labels,
        'vae_score': vae_scores,
        'baseline_score': baseline_scores,
        'is_anomaly': y_true
    })
    results_path = OUTPUT_DIR / 'detection_results.csv'
    results_df.to_csv(results_path, index=False)
    print(f"✓ Saved results to {results_path}")
    
    # Summary
    print("\n" + "=" * 80)
    print("✅ Training and Evaluation Complete!")
    print("=" * 80)
    
    print(f"\nResults saved to: {OUTPUT_DIR}")
    print(f"\nKey findings:")
    print(f"  - VAE AUC-ROC: {vae_metrics['auc_roc']:.4f}")
    print(f"  - Baseline AUC-ROC: {baseline_metrics['auc_roc']:.4f}")
    print(f"  - VAE F1 Score: {vae_metrics['f1']:.4f}")
    print(f"  - Baseline F1 Score: {baseline_metrics['f1']:.4f}")
    
    if vae_metrics['auc_roc'] > baseline_metrics['auc_roc']:
        improvement = ((vae_metrics['auc_roc'] - baseline_metrics['auc_roc']) / 
                      baseline_metrics['auc_roc'] * 100)
        print(f"\n✨ VAE outperforms baseline by {improvement:.1f}%!")
    
    print(f"\nNext steps:")
    print(f"  1. Review plots: open {plot_path}")
    print(f"  2. Analyze results: {results_path}")
    print(f"  3. Update Paper 2 with these results")
    print(f"  4. Add plots to figures folder")

if __name__ == "__main__":
    try:
        # Install sklearn if needed
        try:
            from sklearn.preprocessing import StandardScaler
        except ImportError:
            print("Installing scikit-learn...")
            import subprocess
            subprocess.check_call([sys.executable, "-m", "pip", "install", "scikit-learn"])
            from sklearn.preprocessing import StandardScaler
        
        main()
    except Exception as e:
        print(f"\n✗ Error: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
