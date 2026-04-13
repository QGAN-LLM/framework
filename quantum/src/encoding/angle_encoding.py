"""
Angle encoding for classical financial features.
Maps each feature dimension to a rotation angle of a qubit.
"""

import torch
import pennylane as qml
import numpy as np


class AngleEncoding:
    """
    Angle encoding: maps classical data to qubit rotation angles.
    
    Each feature x_i is mapped to a rotation on qubit i:
        RY(π * x_i) or RY(2π * x_i) depending on normalization
    """
    
    def __init__(self, n_qubits: int, scale: float = np.pi):
        """
        Args:
            n_qubits: Number of qubits (must match feature dimension)
            scale: Scaling factor for angles (default: π)
        """
        self.n_qubits = n_qubits
        self.scale = scale
    
    def encode(self, features: torch.Tensor, wires: list):
        """
        Encode features into quantum circuit using RY rotations.
        
        Args:
            features: [batch_size, n_qubits] feature tensor
            wires: List of qubit indices
        """
        # Ensure features are in range [0, 1] for encoding
        features_clipped = torch.clamp(features, 0.0, 1.0)
        
        for i in range(min(self.n_qubits, features.shape[-1])):
            angle = self.scale * features_clipped[..., i]
            qml.RY(angle, wires=wires[i])
    
    def encode_rx(self, features: torch.Tensor, wires: list):
        """Encode using RX rotation."""
        features_clipped = torch.clamp(features, 0.0, 1.0)
        for i in range(min(self.n_qubits, features.shape[-1])):
            angle = self.scale * features_clipped[..., i]
            qml.RX(angle, wires=wires[i])
    
    def encode_rz(self, features: torch.Tensor, wires: list):
        """Encode using RZ rotation."""
        features_clipped = torch.clamp(features, 0.0, 1.0)
        for i in range(min(self.n_qubits, features.shape[-1])):
            angle = self.scale * features_clipped[..., i]
            qml.RZ(angle, wires=wires[i])
    
    def encode_full(self, features: torch.Tensor, wires: list):
        """
        Encode using all three rotation axes (RX, RY, RZ).
        Provides richer expressibility.
        """
        features_clipped = torch.clamp(features, 0.0, 1.0)
        for i in range(min(self.n_qubits, features.shape[-1])):
            angle_x = self.scale * features_clipped[..., i]
            angle_y = self.scale * features_clipped[..., i]
            angle_z = self.scale * features_clipped[..., i]
            qml.RX(angle_x, wires=wires[i])
            qml.RY(angle_y, wires=wires[i])
            qml.RZ(angle_z, wires=wires[i])