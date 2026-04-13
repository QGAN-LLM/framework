"""
Adaptive noise scheduling for quantum circuits.
Implements various annealing schedules for noise injection.
"""

import numpy as np


class NoiseScheduler:
    """
    Adaptive noise scheduling for regularization.
    Supports linear, exponential, and cosine annealing schedules.
    """
    
    def __init__(self, initial_strength: float = 0.01, schedule: str = "linear"):
        """
        Args:
            initial_strength: Starting noise strength
            schedule: Annealing schedule ('linear', 'exponential', 'cosine', 'constant')
        """
        self.initial_strength = initial_strength
        self.schedule = schedule
    
    def get_strength(self, epoch: int, total_epochs: int) -> float:
        """
        Get noise strength for current epoch.
        
        Args:
            epoch: Current training epoch (0-indexed)
            total_epochs: Total number of training epochs
        
        Returns:
            Noise strength for this epoch
        """
        if total_epochs <= 1:
            return self.initial_strength
        
        progress = epoch / (total_epochs - 1)
        
        if self.schedule == 'linear':
            # Linear decay: noise → 0
            strength = self.initial_strength * (1 - progress)
        
        elif self.schedule == 'exponential':
            # Exponential decay: noise decays faster initially
            strength = self.initial_strength * np.exp(-5 * progress)
        
        elif self.schedule == 'cosine':
            # Cosine decay: smooth transition
            strength = self.initial_strength * (np.cos(np.pi * progress) + 1) / 2
        
        elif self.schedule == 'constant':
            # Constant noise (no annealing)
            strength = self.initial_strength
        
        else:
            raise ValueError(f"Unknown schedule: {self.schedule}")
        
        return max(0.0, min(self.initial_strength, strength))
    
    def get_adaptive_threshold(self, gradient_norm: float, baseline_norm: float) -> float:
        """
        Adaptive noise based on gradient magnitude.
        Higher noise when gradients are small (potential barren plateau).
        
        Args:
            gradient_norm: Current gradient norm
            baseline_norm: Reference gradient norm
        
        Returns:
            Adjusted noise strength
        """
        if baseline_norm <= 0:
            return self.initial_strength
        
        ratio = gradient_norm / baseline_norm
        # Increase noise when gradients are small
        strength = self.initial_strength * (1 + (1 - min(1.0, ratio)))
        
        return min(self.initial_strength * 2, strength)