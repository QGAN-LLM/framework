"""
Quantum Generator for QGAN using PennyLane.
Implements parameterized quantum circuit for synthetic data generation.
"""

import torch
import torch.nn as nn
import pennylane as qml
import numpy as np
from typing import Optional, Dict, Tuple
import sys
import os

# Add parent directory to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from circuits.circuit_b import CircuitB
from circuits.circuit_a import CircuitA
from noise.depolarizing import DepolarizingNoise
from noise.noise_scheduler import NoiseScheduler
from encoding.angle_encoding import AngleEncoding
from encoding.amplitude_encoding import AmplitudeEncoding


class QuantumGenerator(nn.Module):
    """
    Quantum Generator for QGAN.
    Produces synthetic financial data using parameterized quantum circuits.
    """
    
    def __init__(
        self,
        n_qubits: int = 20,
        n_layers: int = 4,
        latent_dim: int = 32,
        output_dim: int = 20,  # Number of measurement outputs
        circuit_type: str = 'circuit_b',
        use_noise: bool = True,
        noise_strength: float = 0.01,
        noise_schedule: str = 'linear',
        encoding: str = 'angle',
        device: str = 'default.qubit',
        shots: int = 1000,
        seed: int = 42
    ):
        super().__init__()
        
        self.n_qubits = n_qubits
        self.n_layers = n_layers
        self.latent_dim = latent_dim
        self.output_dim = output_dim
        self.circuit_type = circuit_type
        self.use_noise = use_noise
        self.noise_strength = noise_strength
        self.encoding = encoding
        self.device = device
        self.shots = shots
        self.seed = seed
        
        # Latent vector processor
        self.latent_processor = nn.Sequential(
            nn.Linear(latent_dim, 128),
            nn.ReLU(),
            nn.Linear(128, 256),
            nn.ReLU(),
            nn.Linear(256, n_qubits * 2)  # Output for rotation angles
        )
        
        # Initialize quantum circuit
        if circuit_type == 'circuit_b':
            self.circuit = CircuitB(
                n_qubits=n_qubits,
                n_layers=n_layers,
                device=device,
                shots=shots,
                noise_strength=noise_strength,
                use_noise=use_noise,
                seed=seed
            )
        elif circuit_type == 'circuit_a':
            self.circuit = CircuitA(
                n_qubits=n_qubits,
                n_layers=n_layers,
                device=device,
                shots=shots,
                seed=seed
            )
        else:
            raise ValueError(f"Unknown circuit type: {circuit_type}")
        
        # Noise scheduler
        self.noise_scheduler = NoiseScheduler(noise_strength, noise_schedule)
        
        # Encoding modules
        self.angle_encoding = AngleEncoding(n_qubits)
        self.amplitude_encoding = AmplitudeEncoding(n_qubits, n_qubits)
        
        # Output layer (map quantum measurements to financial features)
        self.output_layer = nn.Sequential(
            nn.Linear(n_qubits, 64),
            nn.ReLU(),
            nn.Linear(64, output_dim)
        )
        
        # Set random seeds
        torch.manual_seed(seed)
        np.random.seed(seed)
    
    def forward(
        self, 
        latent: torch.Tensor, 
        epoch: Optional[int] = None,
        total_epochs: Optional[int] = None
    ) -> torch.Tensor:
        """
        Generate synthetic data from latent vector.
        
        Args:
            latent: [batch_size, latent_dim] latent vectors
            epoch: Current training epoch (for adaptive noise)
            total_epochs: Total training epochs
        
        Returns:
            Generated samples [batch_size, output_dim]
        """
        batch_size = latent.shape[0]
        
        # Process latent vector to rotation angles
        latent_encoded = self.latent_processor(latent)
        latent_encoded = latent_encoded.view(batch_size, self.n_qubits, 2)
        
        # Update noise strength if adaptive
        if epoch is not None and total_epochs is not None and self.use_noise:
            adaptive_strength = self.noise_scheduler.get_strength(epoch, total_epochs)
            self.circuit.noise_strength = adaptive_strength
        
        # Generate samples for each batch element
        samples = []
        for i in range(batch_size):
            # Encode latent into circuit parameters
            encoding_params = latent_encoded[i]
            
            # Execute quantum circuit
            measurement = self.circuit.forward(x=encoding_params)
            samples.append(measurement)
        
        samples = torch.stack(samples)
        
        # Map quantum measurements to financial features
        output = self.output_layer(samples)
        
        return output
    
    def generate_synthetic_data(self, n_samples: int) -> torch.Tensor:
        """
        Generate synthetic data for evaluation.
        
        Args:
            n_samples: Number of samples to generate
        
        Returns:
            Synthetic dataset [n_samples, output_dim]
        """
        self.eval()
        with torch.no_grad():
            latent = torch.randn(n_samples, self.latent_dim)
            synthetic = self.forward(latent)
        return synthetic
    
    def get_parameter_count(self) -> int:
        """Return total number of trainable parameters."""
        classical_params = sum(p.numel() for p in self.latent_processor.parameters())
        classical_params += sum(p.numel() for p in self.output_layer.parameters())
        quantum_params = self.circuit.get_parameter_count()
        return classical_params + quantum_params