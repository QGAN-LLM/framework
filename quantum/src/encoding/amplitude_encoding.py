"""
Amplitude encoding for classical financial features.
Encodes normalized feature vectors into quantum state amplitudes.
"""

import torch
import pennylane as qml
import numpy as np


class AmplitudeEncoding:
    """
    Amplitude encoding: maps normalized feature vector to quantum state.
    
    Requires n_qubits such that 2^n_qubits >= feature_dimension.
    The feature vector is normalized to unit L2 norm.
    """
    
    def __init__(self, n_qubits: int, feature_dim: int):
        """
        Args:
            n_qubits: Number of qubits (must satisfy 2^n_qubits >= feature_dim)
            feature_dim: Dimension of input feature vector
        """
        self.n_qubits = n_qubits
        self.feature_dim = feature_dim
        self.state_dim = 2 ** n_qubits
        
        if self.state_dim < feature_dim:
            raise ValueError(f"State dimension {self.state_dim} < feature dimension {feature_dim}")
    
    def normalize(self, features: torch.Tensor) -> torch.Tensor:
        """Normalize feature vector to unit L2 norm."""
        norm = torch.norm(features, p=2, dim=-1, keepdim=True)
        norm = torch.where(norm == 0, torch.ones_like(norm), norm)
        return features / norm
    
    def pad(self, features: torch.Tensor) -> torch.Tensor:
        """Pad feature vector to state dimension with zeros."""
        batch_size = features.shape[0]
        padded = torch.zeros(batch_size, self.state_dim, dtype=features.dtype)
        padded[:, :self.feature_dim] = features
        return padded
    
    def encode(self, features: torch.Tensor, wires: list):
        """
        Encode features into quantum circuit via amplitude encoding.
        
        Args:
            features: [batch_size, feature_dim] feature tensor
            wires: List of qubit indices
        """
        # Normalize and pad
        features_norm = self.normalize(features)
        features_padded = self.pad(features_norm)
        
        # Amplitude encoding (requires state vector preparation)
        qml.AmplitudeEmbedding(
            features=features_padded,
            wires=wires,
            normalize=True,
            pad_with=0.0
        )
    
    def encode_basis(self, features: torch.Tensor, wires: list):
        """
        Basis encoding: maps binary features to computational basis states.
        
        Args:
            features: Binary tensor [batch_size, n_qubits] with values in {0,1}
            wires: List of qubit indices
        """
        for i in range(min(self.n_qubits, features.shape[-1])):
            if features[..., i] > 0.5:
                qml.PauliX(wires=wires[i])