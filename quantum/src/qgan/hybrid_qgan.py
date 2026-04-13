"""
Hybrid QGAN: Quantum Generator + Classical Discriminator.
Implements adversarial training for synthetic financial data generation.
"""

import torch
import torch.nn as nn
import torch.optim as optim
from typing import Dict, Optional, List, Tuple
import numpy as np
from .quantum_generator import QuantumGenerator


class ClassicalDiscriminator(nn.Module):
    """
    Classical discriminator for QGAN.
    Distinguishes real from synthetic financial data.
    """
    
    def __init__(self, input_dim: int = 20, hidden_dim: int = 256):
        super().__init__()
        
        self.model = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.LeakyReLU(0.2),
            nn.Dropout(0.3),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.LeakyReLU(0.2),
            nn.Dropout(0.3),
            nn.Linear(hidden_dim // 2, hidden_dim // 4),
            nn.LeakyReLU(0.2),
            nn.Linear(hidden_dim // 4, 1),
            nn.Sigmoid()
        )
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Return probability that input is real."""
        return self.model(x)


class HybridQGAN:
    """
    Hybrid Quantum Generative Adversarial Network.
    Combines quantum generator with classical discriminator.
    """
    
    def __init__(
        self,
        n_qubits: int = 20,
        n_layers: int = 4,
        latent_dim: int = 32,
        data_dim: int = 20,
        circuit_type: str = 'circuit_b',
        use_noise: bool = True,
        noise_strength: float = 0.01,
        noise_schedule: str = 'linear',
        learning_rate_gen: float = 0.001,
        learning_rate_disc: float = 0.0005,
        gradient_penalty_weight: float = 10.0,
        device: str = 'default.qubit',
        shots: int = 1000,
        seed: int = 42
    ):
        self.n_qubits = n_qubits
        self.n_layers = n_layers
        self.latent_dim = latent_dim
        self.data_dim = data_dim
        self.circuit_type = circuit_type
        self.use_noise = use_noise
        self.noise_strength = noise_strength
        self.noise_schedule = noise_schedule
        self.learning_rate_gen = learning_rate_gen
        self.learning_rate_disc = learning_rate_disc
        self.gradient_penalty_weight = gradient_penalty_weight
        self.device = device
        self.shots = shots
        self.seed = seed
        
        # Initialize models
        self.generator = QuantumGenerator(
            n_qubits=n_qubits,
            n_layers=n_layers,
            latent_dim=latent_dim,
            output_dim=data_dim,
            circuit_type=circuit_type,
            use_noise=use_noise,
            noise_strength=noise_strength,
            noise_schedule=noise_schedule,
            device=device,
            shots=shots,
            seed=seed
        )
        
        self.discriminator = ClassicalDiscriminator(input_dim=data_dim)
        
        # Optimizers
        self.optimizer_G = optim.Adam(
            self.generator.parameters(),
            lr=learning_rate_gen,
            betas=(0.5, 0.999)
        )
        
        self.optimizer_D = optim.Adam(
            self.discriminator.parameters(),
            lr=learning_rate_disc,
            betas=(0.5, 0.999)
        )
        
        # Loss function
        self.criterion = nn.BCELoss()
        
        # Tracking metrics
        self.g_losses = []
        self.d_losses = []
        self.gp_values = []
        
        # Set random seeds
        torch.manual_seed(seed)
        np.random.seed(seed)
    
    def _gradient_penalty(self, real_data: torch.Tensor, fake_data: torch.Tensor) -> torch.Tensor:
        """
        Compute gradient penalty for WGAN-GP.
        """
        batch_size = real_data.shape[0]
        epsilon = torch.rand(batch_size, 1, device=real_data.device)
        epsilon = epsilon.expand_as(real_data)
        
        interpolated = epsilon * real_data + (1 - epsilon) * fake_data
        interpolated.requires_grad_(True)
        
        d_interpolated = self.discriminator(interpolated)
        
        grad = torch.autograd.grad(
            outputs=d_interpolated,
            inputs=interpolated,
            grad_outputs=torch.ones_like(d_interpolated),
            create_graph=True,
            retain_graph=True
        )[0]
        
        grad_norm = grad.norm(2, dim=1)
        gp = ((grad_norm - 1) ** 2).mean()
        
        return gp
    
    def train_step(
        self, 
        real_data: torch.Tensor, 
        epoch: int = 0,
        total_epochs: int = 500
    ) -> Dict[str, float]:
        """
        Single training step for QGAN.
        
        Args:
            real_data: [batch_size, data_dim] real data batch
            epoch: Current epoch number
            total_epochs: Total epochs for adaptive noise
        
        Returns:
            Dictionary with loss metrics
        """
        batch_size = real_data.shape[0]
        
        # Generate latent vectors
        latent = torch.randn(batch_size, self.latent_dim)
        
        # ============================================================
        # Train Discriminator
        # ============================================================
        self.optimizer_D.zero_grad()
        
        # Real data loss
        real_pred = self.discriminator(real_data)
        real_loss = self.criterion(real_pred, torch.ones_like(real_pred))
        
        # Fake data loss
        fake_data = self.generator(latent, epoch, total_epochs)
        fake_pred = self.discriminator(fake_data.detach())
        fake_loss = self.criterion(fake_pred, torch.zeros_like(fake_pred))
        
        # Gradient penalty (WGAN-GP)
        gp = self._gradient_penalty(real_data, fake_data)
        
        d_loss = real_loss + fake_loss + self.gradient_penalty_weight * gp
        d_loss.backward()
        self.optimizer_D.step()
        
        # ============================================================
        # Train Generator
        # ============================================================
        self.optimizer_G.zero_grad()
        
        # Generate new fake data
        fake_data = self.generator(latent, epoch, total_epochs)
        fake_pred = self.discriminator(fake_data)
        g_loss = self.criterion(fake_pred, torch.ones_like(fake_pred))
        
        g_loss.backward()
        self.optimizer_G.step()
        
        # Store metrics
        self.g_losses.append(g_loss.item())
        self.d_losses.append(d_loss.item())
        self.gp_values.append(gp.item())
        
        return {
            'g_loss': g_loss.item(),
            'd_loss': d_loss.item(),
            'gp': gp.item(),
            'real_acc': real_pred.mean().item(),
            'fake_acc': fake_pred.mean().item()
        }
    
    def train(
        self, 
        dataloader: torch.utils.data.DataLoader,
        n_epochs: int = 500,
        validation_data: Optional[torch.Tensor] = None,
        verbose: bool = True
    ) -> Dict[str, List[float]]:
        """
        Full training loop for QGAN.
        
        Args:
            dataloader: DataLoader for real data
            n_epochs: Number of training epochs
            validation_data: Optional validation data for monitoring
            verbose: Print progress
        
        Returns:
            Dictionary with training histories
        """
        for epoch in range(n_epochs):
            epoch_g_loss = 0.0
            epoch_d_loss = 0.0
            n_batches = 0
            
            for batch_idx, real_batch in enumerate(dataloader):
                if isinstance(real_batch, (list, tuple)):
                    real_batch = real_batch[0]
                
                metrics = self.train_step(real_batch, epoch, n_epochs)
                epoch_g_loss += metrics['g_loss']
                epoch_d_loss += metrics['d_loss']
                n_batches += 1
            
            avg_g_loss = epoch_g_loss / n_batches
            avg_d_loss = epoch_d_loss / n_batches
            
            if verbose and (epoch + 1) % 50 == 0:
                print(f"Epoch [{epoch+1}/{n_epochs}] - G Loss: {avg_g_loss:.4f}, D Loss: {avg_d_loss:.4f}")
        
        return {
            'g_losses': self.g_losses,
            'd_losses': self.d_losses,
            'gp_values': self.gp_values
        }
    
    def generate_synthetic_data(self, n_samples: int) -> torch.Tensor:
        """Generate synthetic data using trained generator."""
        return self.generator.generate_synthetic_data(n_samples)
    
    def save_checkpoint(self, filepath: str):
        """Save model checkpoint."""
        torch.save({
            'generator_state_dict': self.generator.state_dict(),
            'discriminator_state_dict': self.discriminator.state_dict(),
            'optimizer_G_state_dict': self.optimizer_G.state_dict(),
            'optimizer_D_state_dict': self.optimizer_D.state_dict(),
            'g_losses': self.g_losses,
            'd_losses': self.d_losses,
            'gp_values': self.gp_values
        }, filepath)
        print(f"Checkpoint saved to {filepath}")
    
    def load_checkpoint(self, filepath: str):
        """Load model checkpoint."""
        checkpoint = torch.load(filepath)
        self.generator.load_state_dict(checkpoint['generator_state_dict'])
        self.discriminator.load_state_dict(checkpoint['discriminator_state_dict'])
        self.optimizer_G.load_state_dict(checkpoint['optimizer_G_state_dict'])
        self.optimizer_D.load_state_dict(checkpoint['optimizer_D_state_dict'])
        self.g_losses = checkpoint['g_losses']
        self.d_losses = checkpoint['d_losses']
        self.gp_values = checkpoint['gp_values']
        print(f"Checkpoint loaded from {filepath}")