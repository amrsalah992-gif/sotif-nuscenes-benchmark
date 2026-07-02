"""
SOTIF-Aware Anomaly Detection using Variational Autoencoder
Implementation for Paper 2

This module implements the VAE-based anomaly detection system
for automotive powertrain FMU behavioral profiling.
"""

import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import IsolationForest
import pickle


class VAEAnomalyDetector:
    """
    Variational Autoencoder for anomaly detection in automotive systems.
    
    Architecture:
    - Encoder: Input(128) -> Dense(256) -> Dense(128) -> Latent(32)
    - Decoder: Latent(32) -> Dense(64) -> Dense(128) -> Dense(256) -> Output(128)
    """
    
    def __init__(self, input_dim=128, latent_dim=32, alpha=0.7):
        """
        Initialize VAE anomaly detector.
        
        Args:
            input_dim: Dimension of input features
            latent_dim: Dimension of latent space
            alpha: Weight for reconstruction error vs latent distance (0.7 recommended)
        """
        self.input_dim = input_dim
        self.latent_dim = latent_dim
        self.alpha = alpha
        self.scaler = StandardScaler()
        self.threshold = None
        self.normal_latent_mean = None
        
        # Build encoder
        self.encoder = self._build_encoder()
        
        # Build decoder
        self.decoder = self._build_decoder()
        
        # Build full VAE
        self.vae = self._build_vae()
        
    def _build_encoder(self):
        """Build encoder network."""
        encoder_inputs = keras.Input(shape=(self.input_dim,))
        x = layers.Dense(256, activation='relu')(encoder_inputs)
        x = layers.Dense(128, activation='relu')(x)
        x = layers.Dense(64, activation='relu')(x)
        
        # Latent space parameters
        z_mean = layers.Dense(self.latent_dim, name='z_mean')(x)
        z_log_var = layers.Dense(self.latent_dim, name='z_log_var')(x)
        
        # Sampling layer
        z = layers.Lambda(self._sampling, name='z')([z_mean, z_log_var])
        
        encoder = keras.Model(encoder_inputs, [z_mean, z_log_var, z], name='encoder')
        return encoder
    
    def _sampling(self, args):
        """Reparameterization trick."""
        z_mean, z_log_var = args
        batch = tf.shape(z_mean)[0]
        dim = tf.shape(z_mean)[1]
        epsilon = tf.random.normal(shape=(batch, dim))
        return z_mean + tf.exp(0.5 * z_log_var) * epsilon
    
    def _build_decoder(self):
        """Build decoder network."""
        latent_inputs = keras.Input(shape=(self.latent_dim,))
        x = layers.Dense(64, activation='relu')(latent_inputs)
        x = layers.Dense(128, activation='relu')(x)
        x = layers.Dense(256, activation='relu')(x)
        decoder_outputs = layers.Dense(self.input_dim)(x)
        
        decoder = keras.Model(latent_inputs, decoder_outputs, name='decoder')
        return decoder
    
    def _build_vae(self):
        """Build complete VAE model."""
        # Define VAE input and output
        vae_inputs = keras.Input(shape=(self.input_dim,))
        z_mean, z_log_var, z = self.encoder(vae_inputs)
        vae_outputs = self.decoder(z)
        
        # Instantiate VAE model
        vae = keras.Model(vae_inputs, vae_outputs, name='vae')
        
        # Add VAE loss
        reconstruction_loss = tf.reduce_mean(
            tf.reduce_sum(
                keras.losses.mean_squared_error(vae_inputs, vae_outputs),
                axis=0
            )
        )
        kl_loss = -0.5 * tf.reduce_mean(
            tf.reduce_sum(
                1 + z_log_var - tf.square(z_mean) - tf.exp(z_log_var),
                axis=1
            )
        )
        vae_loss = reconstruction_loss + kl_loss
        vae.add_loss(vae_loss)
        
        return vae
    
    def train(self, normal_data, epochs=100, batch_size=256, validation_split=0.2):
        """
        Train VAE on normal operating data.
        
        Args:
            normal_data: numpy array of shape (n_samples, n_features)
            epochs: Number of training epochs
            batch_size: Batch size for training
            validation_split: Fraction of data for validation
            
        Returns:
            history: Training history
        """
        # Normalize data
        normal_data_scaled = self.scaler.fit_transform(normal_data)
        
        # Compile VAE
        self.vae.compile(optimizer=keras.optimizers.Adam(learning_rate=0.001))
        
        # Train
        history = self.vae.fit(
            normal_data_scaled,
            normal_data_scaled,
            epochs=epochs,
            batch_size=batch_size,
            validation_split=validation_split,
            verbose=1,
            callbacks=[
                keras.callbacks.EarlyStopping(
                    monitor='val_loss',
                    patience=10,
                    restore_best_weights=True
                )
            ]
        )
        
        # Compute threshold on validation set
        val_size = int(len(normal_data_scaled) * validation_split)
        val_data = normal_data_scaled[-val_size:]
        val_scores = self._compute_anomaly_scores(val_data)
        self.threshold = np.percentile(val_scores, 99)  # 99th percentile
        
        # Compute normal latent mean for distance calculation
        z_mean, _, _ = self.encoder.predict(normal_data_scaled, verbose=0)
        self.normal_latent_mean = np.mean(z_mean, axis=0)
        
        print(f"Training complete. Threshold set to: {self.threshold:.4f}")
        
        return history
    
    def _compute_anomaly_scores(self, data_scaled):
        """Compute anomaly scores for scaled data."""
        # Get latent representation
        z_mean, _, _ = self.encoder.predict(data_scaled, verbose=0)
        
        # Get reconstruction
        reconstructed = self.vae.predict(data_scaled, verbose=0)
        
        # Reconstruction error
        reconstruction_error = np.mean((data_scaled - reconstructed) ** 2, axis=1)
        
        # Latent distance
        if self.normal_latent_mean is not None:
            latent_distance = np.mean((z_mean - self.normal_latent_mean) ** 2, axis=1)
        else:
            latent_distance = np.zeros(len(data_scaled))
        
        # Combined score
        scores = self.alpha * reconstruction_error + (1 - self.alpha) * latent_distance
        
        return scores
    
    def detect(self, test_data):
        """
        Detect anomalies in test data.
        
        Args:
            test_data: numpy array of shape (n_samples, n_features)
            
        Returns:
            predictions: Binary array (1 = anomaly, 0 = normal)
            scores: Anomaly scores
        """
        # Scale data
        test_data_scaled = self.scaler.transform(test_data)
        
        # Compute scores
        scores = self._compute_anomaly_scores(test_data_scaled)
        
        # Classify
        predictions = (scores > self.threshold).astype(int)
        
        return predictions, scores
    
    def explain_anomaly(self, anomaly_sample):
        """
        Explain which features contribute most to anomaly.
        
        Args:
            anomaly_sample: Single sample (1D array)
            
        Returns:
            feature_contributions: Array of feature importance scores
        """
        sample_scaled = self.scaler.transform(anomaly_sample.reshape(1, -1))
        reconstructed = self.vae.predict(sample_scaled, verbose=0)
        
        # Feature-wise reconstruction error
        feature_contributions = np.abs(sample_scaled - reconstructed).flatten()
        
        return feature_contributions
    
    def save(self, filepath):
        """Save model to disk."""
        self.vae.save(f"{filepath}_vae.h5")
        with open(f"{filepath}_config.pkl", 'wb') as f:
            pickle.dump({
                'scaler': self.scaler,
                'threshold': self.threshold,
                'normal_latent_mean': self.normal_latent_mean,
                'alpha': self.alpha
            }, f)
    
    def load(self, filepath):
        """Load model from disk."""
        self.vae = keras.models.load_model(f"{filepath}_vae.h5", compile=False)
        with open(f"{filepath}_config.pkl", 'rb') as f:
            config = pickle.load(f)
            self.scaler = config['scaler']
            self.threshold = config['threshold']
            self.normal_latent_mean = config['normal_latent_mean']
            self.alpha = config['alpha']


class IsolationForestBaseline:
    """Isolation Forest baseline for comparison."""
    
    def __init__(self, contamination=0.01):
        """
        Initialize Isolation Forest.
        
        Args:
            contamination: Expected proportion of anomalies
        """
        self.model = IsolationForest(
            contamination=contamination,
            random_state=42,
            n_estimators=100
        )
        self.scaler = StandardScaler()
    
    def train(self, normal_data):
        """Train on normal data."""
        normal_data_scaled = self.scaler.fit_transform(normal_data)
        self.model.fit(normal_data_scaled)
    
    def detect(self, test_data):
        """Detect anomalies."""
        test_data_scaled = self.scaler.transform(test_data)
        predictions = self.model.predict(test_data_scaled)
        # Convert to 0/1 (IsolationForest uses -1/1)
        predictions = (predictions == -1).astype(int)
        scores = -self.model.score_samples(test_data_scaled)
        return predictions, scores


def compute_metrics(y_true, y_pred):
    """
    Compute detection performance metrics.
    
    Args:
        y_true: True labels (0=normal, 1=anomaly)
        y_pred: Predicted labels (0=normal, 1=anomaly)
        
    Returns:
        metrics: Dictionary of performance metrics
    """
    from sklearn.metrics import precision_score, recall_score, f1_score, confusion_matrix
    
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
    
    metrics = {
        'TPR': tp / (tp + fn) if (tp + fn) > 0 else 0,  # True Positive Rate
        'FPR': fp / (fp + tn) if (fp + tn) > 0 else 0,  # False Positive Rate
        'Precision': precision_score(y_true, y_pred, zero_division=0),
        'Recall': recall_score(y_true, y_pred, zero_division=0),
        'F1': f1_score(y_true, y_pred, zero_division=0),
        'TP': tp,
        'FP': fp,
        'TN': tn,
        'FN': fn
    }
    
    return metrics


def plot_anomaly_scores(scores, labels, threshold, title="Anomaly Detection"):
    """Plot anomaly scores over time."""
    plt.figure(figsize=(12, 4))
    
    # Plot scores
    normal_mask = labels == 0
    anomaly_mask = labels == 1
    
    plt.scatter(np.where(normal_mask)[0], scores[normal_mask], 
                c='blue', alpha=0.5, s=10, label='Normal')
    plt.scatter(np.where(anomaly_mask)[0], scores[anomaly_mask], 
                c='red', alpha=0.7, s=30, label='Anomaly')
    
    # Threshold line
    plt.axhline(y=threshold, color='green', linestyle='--', label='Threshold')
    
    plt.xlabel('Sample Index')
    plt.ylabel('Anomaly Score')
    plt.title(title)
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    
    return plt.gcf()


def plot_roc_curve(y_true, scores_vae, scores_baseline):
    """Plot ROC curves comparing VAE and baseline."""
    from sklearn.metrics import roc_curve, auc
    
    # Compute ROC curves
    fpr_vae, tpr_vae, _ = roc_curve(y_true, scores_vae)
    fpr_baseline, tpr_baseline, _ = roc_curve(y_true, scores_baseline)
    
    auc_vae = auc(fpr_vae, tpr_vae)
    auc_baseline = auc(fpr_baseline, tpr_baseline)
    
    # Plot
    plt.figure(figsize=(8, 6))
    plt.plot(fpr_vae, tpr_vae, label=f'VAE (AUC = {auc_vae:.3f})', linewidth=2)
    plt.plot(fpr_baseline, tpr_baseline, label=f'Isolation Forest (AUC = {auc_baseline:.3f})', linewidth=2)
    plt.plot([0, 1], [0, 1], 'k--', label='Random', linewidth=1)
    
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title('ROC Curve Comparison')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    
    return plt.gcf()


if __name__ == "__main__":
    """Example usage"""
    
    # Generate synthetic data for demonstration
    np.random.seed(42)
    
    # Normal data (nominal operating conditions)
    normal_data = np.random.randn(10000, 128) * 0.5
    
    # Anomalous data (edge cases)
    anomalous_data = np.random.randn(1000, 128) * 2.0 + 3.0
    
    # Combine for testing
    test_data = np.vstack([normal_data[:500], anomalous_data[:100]])
    test_labels = np.array([0]*500 + [1]*100)
    
    print("=" * 60)
    print("VAE Anomaly Detector - Example Usage")
    print("=" * 60)
    
    # Train VAE
    print("\n1. Training VAE...")
    vae_detector = VAEAnomalyDetector(input_dim=128, latent_dim=32)
    history = vae_detector.train(normal_data, epochs=50, batch_size=256)
    
    # Train baseline
    print("\n2. Training Isolation Forest baseline...")
    baseline_detector = IsolationForestBaseline()
    baseline_detector.train(normal_data)
    
    # Test VAE
    print("\n3. Testing VAE...")
    vae_preds, vae_scores = vae_detector.detect(test_data)
    vae_metrics = compute_metrics(test_labels, vae_preds)
    
    # Test baseline
    print("\n4. Testing Isolation Forest...")
    baseline_preds, baseline_scores = baseline_detector.detect(test_data)
    baseline_metrics = compute_metrics(test_labels, baseline_preds)
    
    # Print results
    print("\n" + "=" * 60)
    print("RESULTS")
    print("=" * 60)
    print("\nVAE Anomaly Detector:")
    print(f"  TPR (Known Unsafe):     {vae_metrics['TPR']*100:.1f}%")
    print(f"  FPR:                     {vae_metrics['FPR']*100:.1f}%")
    print(f"  F1 Score:                {vae_metrics['F1']:.3f}")
    
    print("\nIsolation Forest Baseline:")
    print(f"  TPR (Known Unsafe):     {baseline_metrics['TPR']*100:.1f}%")
    print(f"  FPR:                     {baseline_metrics['FPR']*100:.1f}%")
    print(f"  F1 Score:                {baseline_metrics['F1']:.3f}")
    
    print("\nImprovement:")
    tpr_improvement = (vae_metrics['TPR'] - baseline_metrics['TPR']) * 100
    print(f"  TPR Improvement:         +{tpr_improvement:.1f}%")
    
    # Save model
    print("\n5. Saving model...")
    vae_detector.save("models/vae_anomaly_detector")
    print("   Model saved to models/vae_anomaly_detector")
    
    print("\n" + "=" * 60)
    print("Example complete! Modify this code for your specific use case.")
    print("=" * 60)
