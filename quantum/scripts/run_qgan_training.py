#!/usr/bin/env python3
"""
Main training script for QGAN-LLM framework.
Runs hybrid QGAN training on EUR/USD financial data.
"""

import os
import sys
import argparse
import yaml
import torch
import numpy as np
import pandas as pd
from torch.utils.data import DataLoader, TensorDataset
import matplotlib.pyplot as plt

# Add parent directories to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.qgan.hybrid_qgan import HybridQGAN


def load_config(config_path: str) -> dict:
    """Load configuration from YAML file."""
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    return config


def create_synthetic_data(seed: int = 42) -> pd.DataFrame:
    """
    Create synthetic EUR/USD data for demonstration.
    In production, this would load real data from Dukascopy.
    """
    np.random.seed(seed)
    
    dates = pd.date_range('2010-01-01', '2025-12-31', freq='1min')
    n_samples = len(dates)
    
    # Simulate realistic price dynamics
    returns = np.random.randn(n_samples) * 0.0001
    price = 1.1 * np.exp(np.cumsum(returns))
    volume = np.random.poisson(1000, n_samples)
    
    data = pd.DataFrame({
        'close': price,
        'volume': volume,
        'high': price * (1 + np.abs(np.random.randn(n_samples) * 0.0005)),
        'low': price * (1 - np.abs(np.random.randn(n_samples) * 0.0005)),
        'open': price * (1 + np.random.randn(n_samples) * 0.0002)
    }, index=dates)
    
    return data


def prepare_data(data: pd.DataFrame, window_size: int = 60, feature_dim: int = 20):
    """
    Prepare data for QGAN training.
    Extract features and create sliding windows.
    """
    # Calculate returns
    returns = np.diff(np.log(data['close'].values))
    returns = np.insert(returns, 0, 0)
    
    # Create feature matrix
    features = []
    
    # Price features
    features.append(data['close'].values / data['close'].mean())
    features.append(returns)
    features.append(data['volume'].values / data['volume'].mean())
    
    # Technical indicators (simplified)
    sma_20 = data['close'].rolling(20).mean().values
    sma_50 = data['close'].rolling(50).mean().values
    
    features.append(sma_20 / data['close'].mean())
    features.append(sma_50 / data['close'].mean())
    
    # Volatility (rolling std)
    vol_20 = returns.reshape(-1)
    vol_20 = pd.Series(vol_20).rolling(20).std().values
    features.append(np.nan_to_num(vol_20, 0))
    
    # Stack features
    features = np.stack(features, axis=1)
    features = np.nan_to_num(features, 0)
    
    # Normalize features
    from sklearn.preprocessing import StandardScaler
    scaler = StandardScaler()
    features = scaler.fit_transform(features)
    
    # Create sliding windows
    X = []
    for i in range(len(features) - window_size):
        X.append(features[i:i+window_size].flatten())
    
    X = np.array(X)
    
    # Reduce to feature_dim using PCA
    from sklearn.decomposition import PCA
    pca = PCA(n_components=feature_dim)
    X = pca.fit_transform(X)
    
    return torch.tensor(X, dtype=torch.float32), scaler, pca


def plot_training_history(g_losses, d_losses, save_path='results/training_history.png'):
    """Plot training loss curves."""
    plt.figure(figsize=(12, 5))
    
    plt.subplot(1, 2, 1)
    plt.plot(g_losses, label='Generator Loss', alpha=0.7)
    plt.xlabel('Iteration')
    plt.ylabel('Loss')
    plt.title('Generator Training Loss')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    plt.subplot(1, 2, 2)
    plt.plot(d_losses, label='Discriminator Loss', alpha=0.7, color='orange')
    plt.xlabel('Iteration')
    plt.ylabel('Loss')
    plt.title('Discriminator Training Loss')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.show()
    print(f"Training history saved to {save_path}")


def main():
    parser = argparse.ArgumentParser(description='Train QGAN for financial data')
    parser.add_argument('--config', type=str, default='config/quantum_config.yaml',
                        help='Path to configuration file')
    parser.add_argument('--backend', type=str, default='default.qubit',
                        help='Quantum backend to use')
    parser.add_argument('--noise', type=str, default='depolarizing',
                        help='Noise model to use')
    parser.add_argument('--noise-strength', type=float, default=0.01,
                        help='Noise strength for regularization')
    parser.add_argument('--epochs', type=int, default=500,
                        help='Number of training epochs')
    parser.add_argument('--batch-size', type=int, default=32,
                        help='Training batch size')
    parser.add_argument('--save-dir', type=str, default='results/qgan',
                        help='Directory to save results')
    parser.add_argument('--seed', type=int, default=42,
                        help='Random seed for reproducibility')
    
    args = parser.parse_args()
    
    # Create save directory
    os.makedirs(args.save_dir, exist_ok=True)
    
    # Set random seeds
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    
    print("=" * 60)
    print("QGAN-LLM Framework Training")
    print("=" * 60)
    print(f"Configuration:")
    print(f"  Backend: {args.backend}")
    print(f"  Noise: {args.noise} (strength: {args.noise_strength})")
    print(f"  Epochs: {args.epochs}")
    print(f"  Batch size: {args.batch_size}")
    print(f"  Random seed: {args.seed}")
    print("=" * 60)
    
    # Load or create data
    print("\n[1] Loading financial data...")
    data = create_synthetic_data(args.seed)
    print(f"    Loaded {len(data)} data points")
    
    # Prepare data for training
    print("\n[2] Preparing data...")
    X, scaler, pca = prepare_data(data, feature_dim=20)
    print(f"    Feature shape: {X.shape}")
    
    # Create dataloader
    dataset = TensorDataset(X)
    dataloader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True)
    
    # Initialize QGAN
    print("\n[3] Initializing QGAN...")
    qgan = HybridQGAN(
        n_qubits=20,
        n_layers=4,
        latent_dim=32,
        data_dim=20,
        circuit_type='circuit_b',
        use_noise=(args.noise != 'none'),
        noise_strength=args.noise_strength,
        learning_rate_gen=0.001,
        learning_rate_disc=0.0005,
        device=args.backend,
        shots=1000,
        seed=args.seed
    )
    print(f"    Generator parameters: {qgan.generator.get_parameter_count()}")
    print(f"    Discriminator parameters: {sum(p.numel() for p in qgan.discriminator.parameters())}")
    
    # Train QGAN
    print("\n[4] Training QGAN...")
    history = qgan.train(dataloader, n_epochs=args.epochs, verbose=True)
    
    # Generate synthetic data
    print("\n[5] Generating synthetic data...")
    synthetic = qgan.generate_synthetic_data(10000)
    print(f"    Generated {synthetic.shape[0]} synthetic samples")
    
    # Save results
    print("\n[6] Saving results...")
    qgan.save_checkpoint(os.path.join(args.save_dir, 'qgan_checkpoint.pt'))
    np.save(os.path.join(args.save_dir, 'synthetic_data.npy'), synthetic.numpy())
    
    # Plot training history
    plot_training_history(
        qgan.g_losses, 
        qgan.d_losses,
        save_path=os.path.join(args.save_dir, 'training_history.png')
    )
    
    print("\n" + "=" * 60)
    print("Training Complete!")
    print(f"Results saved to {args.save_dir}")
    print("=" * 60)
    
    return qgan, history


if __name__ == "__main__":
    qgan, history = main()