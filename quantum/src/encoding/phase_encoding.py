"""
Phase encoding for temporal patterns in financial data.
Encodes features into quantum phases for capturing periodic structures.
"""

import torch
import pennylane as qml
import numpy as np


class PhaseEncoding:
    """
    Phase encoding: maps features to phase shifts in quantum states.
    Particularly useful for capturing periodic patterns in financial time series.
    """
    
    def __init__(self, n_qubits: int, scale: float = 2 * np.pi):
        """
        Args:
            n_qubits: Number of qubits
            scale: Scaling factor for phases (default: 2π)
        """
        self.n_qubits = n_qubits
        self.scale = scale
    
    def encode_z(self, features: torch.Tensor, wires: list):
        """
        Encode using RZ gates (phase shifts).
        
        Args:
            features: [batch_size, n_qubits] feature tensor
            wires: List of qubit indices
        """
        features_clipped = torch.clamp(features, -1.0, 1.0)
        for i in range(min(self.n_qubits, features.shape[-1])):
            phase = self.scale * features_clipped[..., i]
            qml.RZ(phase, wires=wires[i])
    
    def encode_controlled(self, features: torch.Tensor, wires: list):
        """
        Encode using controlled phase shifts (CRZ).
        Captures pairwise phase correlations.
        """
        features_clipped = torch.clamp(features, -1.0, 1.0)
        for i in range(min(self.n_qubits - 1, features.shape[-1])):
            phase = self.scale * features_clipped[..., i]
            qml.CRZ(phase, wires=[wires[i], wires[i + 1]])
    
    def encode_fourier(self, frequencies: torch.Tensor, wires: list):
        """
        Encode Fourier frequencies as phases.
        Useful for capturing cyclical patterns in financial data.
        
        Args:
            frequencies: Frequency components [batch_size, n_qubits]
            wires: List of qubit indices
        """
        for i in range(min(self.n_qubits, frequencies.shape[-1])):
            # Phase = 2π * frequency * t (t is implicit)
            phase = 2 * np.pi * frequencies[..., i]
            qml.RZ(phase, wires=wires[i])