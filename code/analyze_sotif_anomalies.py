#!/usr/bin/env python3
"""
SOTIF Anomaly Detection using Isolation Forest and Autoencoder (sklearn)
Works with Python 3.13 (no TensorFlow/PyTorch needed for quick results)
"""

import sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from pathlib import Path

# Configuration
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = PROJECT_ROOT / 'data/processed/nuscenes_features.csv'
OUTPUT_DIR = PROJECT_ROOT / 'results'
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

FEATURE_COLUMNS = [
    'velocity', 'acceleration', 'jerk', 'yaw',
    'num_objects', 'num_vehicles', 'num_pedestrians',
    'min_distance_to_object', 'time_of_day',
    'is_night', 'has_rain', 'has_jaywalker',
    'has_difficult_lighting', 'has_construction', 'high_pedestrian_activity',
]

def load_data(csv_path):
    """Load and prepare nuScenes data"""
    print(f"Loading data from {csv_path}...")
    df = pd.read_csv(csv_path)
    
    print(f"✓ Loaded {len(df)} samples\n")
    print("SOTIF Label Distribution:")
    print(df['sotif_label'].value_counts())
    
    X = df[FEATURE_COLUMNS].values
    y = df['sotif_label'].values
    
    return X, y, FEATURE_COLUMNS

def train_and_evaluate():
    """Train models and evaluate"""
    print("=" * 80)
    print("SOTIF Anomaly Detection on nuScenes Dataset")
    print("=" * 80 + "\n")
    
    # Load data
    X, labels, features = load_data(DATA_PATH)
    
    # Normalize
    from sklearn.preprocessing import StandardScaler
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    
    # Split: nominal for training, all for testing
    nominal_mask = labels == 'nominal'
    X_train = X_scaled[nominal_mask]
    X_test = X_scaled
    
    print(f"\nTraining samples (nominal): {len(X_train)}")
    print(f"Test samples (all): {len(X_test)}\n")
    
    # Train models
    print("=" * 80)
    print("Training Anomaly Detection Models")
    print("=" * 80)
    
    from sklearn.ensemble import IsolationForest
    from sklearn.svm import OneClassSVM
    from sklearn.neighbors import LocalOutlierFactor
    
    models = {
        'Isolation Forest': IsolationForest(
            n_estimators=100, max_samples=256, contamination=0.1, random_state=42
        ),
        'One-Class SVM': OneClassSVM(kernel='rbf', nu=0.05, gamma='scale'),
        'LOF': LocalOutlierFactor(n_neighbors=20, novelty=True, contamination=0.1),
    }
    
    results = {}
    for name, model in models.items():
        print(f"\nTraining {name}...")
        model.fit(X_train)
        
        # Predict
        predictions = model.predict(X_test)
        scores = model.score_samples(X_test) if hasattr(model, 'score_samples') else model.decision_function(X_test)
        
        # Convert to anomaly scores (higher = more anomalous)
        anomaly_scores = -scores
        
        results[name] = {
            'predictions': predictions,
            'scores': anomaly_scores
        }
        
        print(f"✓ {name} trained")
    
    # Evaluate
    print("\n" + "=" * 80)
    print("Evaluation Results")
    print("=" * 80)
    
    # Create binary labels
    y_true = np.array([0 if label == 'nominal' else 1 for label in labels])
    
    from sklearn.metrics import roc_auc_score, precision_score, recall_score, f1_score, roc_curve
    
    for name, result in results.items():
        scores = result['scores']
        
        # Compute metrics
        try:
            auc = roc_auc_score(y_true, scores)
            
            # Use predictions for precision/recall/F1
            y_pred = (result['predictions'] == -1).astype(int)
            precision = precision_score(y_true, y_pred, zero_division=0)
            recall = recall_score(y_true, y_pred, zero_division=0)
            f1 = f1_score(y_true, y_pred, zero_division=0)
            
            print(f"\n{name}:")
            print(f"  AUC-ROC: {auc:.4f}")
            print(f"  Precision: {precision:.4f}")
            print(f"  Recall: {recall:.4f}")
            print(f"  F1 Score: {f1:.4f}")
            
            results[name]['metrics'] = {
                'auc': auc,
                'precision': precision,
                'recall': recall,
                'f1': f1
            }
        except Exception as e:
            print(f"\n{name}: Error computing metrics - {e}")
    
    # Visualization
    print("\n" + "=" * 80)
    print("Generating Visualizations")
    print("=" * 80)
    
    fig, axes = plt.subplots(2, 2, figsize=(14, 12))
    
    # ROC curves
    ax = axes[0, 0]
    for name, result in results.items():
        if 'metrics' in result:
            fpr, tpr, _ = roc_curve(y_true, result['scores'])
            auc = result['metrics']['auc']
            ax.plot(fpr, tpr, label=f'{name} (AUC={auc:.3f})', linewidth=2)
    
    ax.plot([0, 1], [0, 1], 'k--', label='Random', linewidth=1)
    ax.set_xlabel('False Positive Rate', fontsize=12)
    ax.set_ylabel('True Positive Rate', fontsize=12)
    ax.set_title('ROC Curves', fontsize=14, fontweight='bold')
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)
    
    # Score distributions by SOTIF category
    ax = axes[0, 1]
    best_model = max(results.items(), key=lambda x: x[1].get('metrics', {}).get('auc', 0))
    model_name, model_result = best_model
    
    for label_cat in ['nominal', 'unknown_safe', 'unknown_unsafe']:
        mask = labels == label_cat
        if mask.sum() > 0:
            ax.hist(model_result['scores'][mask], bins=20, alpha=0.5, label=label_cat)
    
    ax.set_xlabel('Anomaly Score', fontsize=12)
    ax.set_ylabel('Count', fontsize=12)
    ax.set_title(f'{model_name} - Score Distribution by SOTIF Category', fontsize=14, fontweight='bold')
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)
    
    # Performance comparison
    ax = axes[1, 0]
    model_names = list(results.keys())
    aucs = [results[name].get('metrics', {}).get('auc', 0) for name in model_names]
    f1s = [results[name].get('metrics', {}).get('f1', 0) for name in model_names]
    
    x = np.arange(len(model_names))
    width = 0.35
    
    ax.bar(x - width/2, aucs, width, label='AUC-ROC', alpha=0.8)
    ax.bar(x + width/2, f1s, width, label='F1 Score', alpha=0.8)
    
    ax.set_xlabel('Model', fontsize=12)
    ax.set_ylabel('Score', fontsize=12)
    ax.set_title('Model Performance Comparison', fontsize=14, fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels(model_names, rotation=45, ha='right')
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3, axis='y')
    
    # Confusion matrix for best model
    ax = axes[1, 1]
    y_pred = (model_result['predictions'] == -1).astype(int)
    
    from sklearn.metrics import confusion_matrix
    cm = confusion_matrix(y_true, y_pred)
    
    im = ax.imshow(cm, cmap='Blues')
    ax.set_xticks([0, 1])
    ax.set_yticks([0, 1])
    ax.set_xticklabels(['Normal', 'Anomaly'])
    ax.set_yticklabels(['Normal', 'Anomaly'])
    ax.set_xlabel('Predicted', fontsize=12)
    ax.set_ylabel('Actual', fontsize=12)
    ax.set_title(f'Confusion Matrix - {model_name}', fontsize=14, fontweight='bold')
    
    for i in range(2):
        for j in range(2):
            text = ax.text(j, i, cm[i, j], ha="center", va="center", color="black", fontsize=14)
    
    plt.colorbar(im, ax=ax)
    
    plt.tight_layout()
    plot_path = OUTPUT_DIR / 'sotif_anomaly_detection_results.png'
    plt.savefig(plot_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"✓ Saved plots to {plot_path}")

    # Standalone paper figures (avoid cropping artifacts from the 2x2 grid)
    figures_dir = PROJECT_ROOT / 'figures'
    figures_dir.mkdir(exist_ok=True)

    # ROC figure
    fig_roc, ax_roc = plt.subplots(figsize=(3.5, 2.5))
    for name, result in results.items():
        if 'metrics' in result:
            fpr, tpr, _ = roc_curve(y_true, result['scores'])
            auc = result['metrics']['auc']
            ax_roc.plot(fpr, tpr, label=f'{name} (AUC={auc:.3f})', linewidth=2)
    ax_roc.plot([0, 1], [0, 1], 'k--', label='Random', linewidth=1)
    ax_roc.set_xlabel('False Positive Rate', fontsize=11)
    ax_roc.set_ylabel('True Positive Rate', fontsize=11)
    ax_roc.set_title('ROC Curves', fontsize=12, fontweight='bold')
    ax_roc.legend(fontsize=9, loc='lower right')
    ax_roc.grid(True, alpha=0.3)
    ax_roc.set_xlim(0, 1)
    ax_roc.set_ylim(0, 1)
    fig_roc.tight_layout()
    roc_path = figures_dir / 'fig_roc_curves.png'
    roc_path_results = OUTPUT_DIR / 'sotif_anomaly_detection_results_ROC.png'
    fig_roc.savefig(roc_path, dpi=300, bbox_inches='tight')
    fig_roc.savefig(roc_path_results, dpi=300, bbox_inches='tight')
    plt.close(fig_roc)
    print(f"✓ Saved ROC figure to {roc_path}")

    # Score distribution: vertical panels avoid overlapping titles in narrow layouts
    category_info = [
        ('nominal', 'Nominal (n=39)', '#2E86AB'),
        ('unknown_safe', 'Unknown safe (n=358)', '#F18F01'),
        ('unknown_unsafe', 'Unknown unsafe (n=7)', '#C73E1D'),
    ]
    score_xlim = (-0.58, 0.02)
    fig_scores, axes_scores = plt.subplots(3, 1, figsize=(3.5, 3.0), sharex=True)
    for ax_cat, (label_cat, title, color) in zip(axes_scores, category_info):
        mask = labels == label_cat
        scores_cat = model_result['scores'][mask]
        ax_cat.hist(
            scores_cat,
            bins=min(15, max(5, len(scores_cat))),
            density=True,
            color=color,
            alpha=0.85,
            edgecolor='white',
            linewidth=0.6,
        )
        mean_score = scores_cat.mean()
        ax_cat.axvline(
            mean_score,
            color='black',
            linestyle='--',
            linewidth=1.2,
        )
        ax_cat.set_title(title, fontsize=8, fontweight='bold', loc='left', pad=3)
        ax_cat.set_ylabel('Density', fontsize=7)
        ax_cat.set_xlim(score_xlim)
        ax_cat.tick_params(labelsize=7)
        ax_cat.grid(True, alpha=0.3, axis='y')
    for ax_cat in axes_scores[:-1]:
        ax_cat.tick_params(labelbottom=False)
    axes_scores[-1].set_xlabel('One-Class SVM anomaly score', fontsize=8)
    fig_scores.subplots_adjust(hspace=0.42, left=0.16, right=0.98, top=0.96, bottom=0.13)
    score_path = figures_dir / 'fig_score_distribution.png'
    fig_scores.savefig(score_path, dpi=300, bbox_inches='tight', pad_inches=0.04)
    plt.close(fig_scores)
    print(f"✓ Saved score distribution to {score_path}")

    # Combined detection figure for IEEE figure* (single float, no text overlap)
    fig_combined = plt.figure(figsize=(7.0, 6.4))
    gs = fig_combined.add_gridspec(2, 1, height_ratios=[1.0, 1.25], hspace=0.38)

    ax_roc_c = fig_combined.add_subplot(gs[0])
    for name, result in results.items():
        if 'metrics' in result:
            fpr, tpr, _ = roc_curve(y_true, result['scores'])
            auc = result['metrics']['auc']
            ax_roc_c.plot(fpr, tpr, label=f'{name} (AUC={auc:.3f})', linewidth=2)
    ax_roc_c.plot([0, 1], [0, 1], 'k--', label='Random', linewidth=1)
    ax_roc_c.set_xlabel('False Positive Rate', fontsize=10)
    ax_roc_c.set_ylabel('True Positive Rate', fontsize=10)
    ax_roc_c.set_title('(a) ROC curves', fontsize=10, fontweight='bold', loc='left')
    ax_roc_c.legend(fontsize=8, loc='lower right')
    ax_roc_c.grid(True, alpha=0.3)
    ax_roc_c.set_xlim(0, 1)
    ax_roc_c.set_ylim(0, 1)

    gs_scores = gs[1].subgridspec(3, 1, hspace=0.52)
    score_axes = []
    score_xlim = (-0.58, 0.02)
    for row, (label_cat, title, color) in enumerate(category_info):
        ax_cat = fig_combined.add_subplot(gs_scores[row, 0])
        score_axes.append(ax_cat)
        mask = labels == label_cat
        scores_cat = model_result['scores'][mask]
        ax_cat.hist(
            scores_cat,
            bins=min(15, max(5, len(scores_cat))),
            density=True,
            color=color,
            alpha=0.85,
            edgecolor='white',
            linewidth=0.6,
        )
        ax_cat.axvline(scores_cat.mean(), color='black', linestyle='--', linewidth=1.2)
        panel_title = f'(b.{row + 1}) {title}' if row == 0 else title
        ax_cat.set_title(panel_title, fontsize=9, fontweight='bold', loc='left', pad=4)
        ax_cat.set_ylabel('Density', fontsize=8)
        ax_cat.set_xlim(score_xlim)
        ax_cat.tick_params(labelsize=8)
        ax_cat.grid(True, alpha=0.3, axis='y')
    for ax_cat in score_axes[:-1]:
        ax_cat.tick_params(labelbottom=False)
    score_axes[-1].set_xlabel('One-Class SVM anomaly score', fontsize=9)

    combined_path = figures_dir / 'fig_detection_combined.png'
    fig_combined.savefig(combined_path, dpi=300, bbox_inches='tight', pad_inches=0.06)
    plt.close(fig_combined)
    print(f"✓ Saved combined detection figure to {combined_path}")
    
    # Save results
    results_df = pd.DataFrame({
        'sotif_label': labels,
        **{f'{name}_score': results[name]['scores'] for name in results.keys()}
    })
    results_path = OUTPUT_DIR / 'anomaly_scores.csv'
    results_df.to_csv(results_path, index=False)
    print(f"✓ Saved scores to {results_path}")
    
    # Summary
    print("\n" + "=" * 80)
    print("✅ Analysis Complete!")
    print("=" * 80)
    
    best_name, best_result = max(results.items(), key=lambda x: x[1].get('metrics', {}).get('auc', 0))
    print(f"\nBest model: {best_name}")
    print(f"  AUC-ROC: {best_result['metrics']['auc']:.4f}")
    print(f"  F1 Score: {best_result['metrics']['f1']:.4f}")
    
    print(f"\nFiles created:")
    print(f"  - {plot_path}")
    print(f"  - {results_path}")
    
    print(f"\nFor Paper 2:")
    print(f"  - Use these results in Results section")
    print(f"  - Add ROC curve to Figure 3")
    print(f"  - Report AUC-ROC in Table 2")
    print(f"  - Discuss SOTIF category detection in Discussion")

if __name__ == "__main__":
    try:
        import sklearn
        print(f"Using scikit-learn {sklearn.__version__}\n")
    except ImportError:
        print("Installing scikit-learn...")
        import subprocess
        subprocess.check_call([sys.executable, "-m", "pip", "install", "scikit-learn"])
    
    try:
        train_and_evaluate()
    except Exception as e:
        print(f"\n✗ Error: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
