"""
Depolarizing noise injection for quantum circuits.
Used as regularization mechanism (RQ3).
"""

import pennylane as qml
import torch


class DepolarizingNoise:
    """
    Depolarizing noise channel: ρ → (1-p)ρ + p I/2^n.
    Provides differential privacy and gradient obfuscation.
    """
    
    def __init__(self, strength: float = 0.01):
        """
        Args:
            strength: Noise probability p (0 = no noise, 1 = full noise)
        """
        self.strength = strength
    
    def apply(self, wires: list):
        """Apply depolarizing noise to all specified wires."""
        if self.strength > 0:
            for wire in wires:
                qml.DepolarizingChannel(self.strength, wires=wire)
    
    def apply_adaptive(self, wires: list, epoch: int, total_epochs: int):
        """
        Apply noise with adaptive strength based on training progress.
        Higher noise early, lower noise late (annealing).
        """
        # Annealing schedule: noise decays from initial to 0
        progress = epoch / total_epochs
        adaptive_strength = self.strength * (1 - progress)
        
        if adaptive_strength > 0:
            for wire in wires:
                qml.DepolarizingChannel(adaptive_strength, wires=wire)
    
    def get_differential_privacy_epsilon(self, sensitivity: float = 1.0) -> float:
        """
        Compute differential privacy epsilon for given noise strength.
        
        Args:
            sensitivity: L1 sensitivity of the query
        
        Returns:
            epsilon: Privacy budget (lower = more private)
        """
        # Simplified: ε = sensitivity / noise_strength
        return sensitivity / self.strength if self.strength > 0 else float('inf')