"""
Circuit B: High-entanglement quantum circuit for QGAN generator.
Features ring topology entanglement and phase-amplitude encoding.
"""

import torch
import pennylane as qml
import numpy as np
from .base_circuit import BaseQuantumCircuit


class CircuitB(BaseQuantumCircuit):
    """
    High-entanglement circuit with ring topology.
    Optimized for capturing non-local correlations in financial data.
    """
    
    def __init__(
        self,
        n_qubits: int = 20,
        n_layers: int = 4,
        device: str = "default.qubit",
        shots: int = 1000,
        noise_strength: float = 0.01,
        use_noise: bool = True,
        seed: int = 42
    ):
        self.noise_strength = noise_strength
        self.use_noise = use_noise
        super().__init__(n_qubits, n_layers, device, shots, seed)
    
    def _initialize_parameters(self) -> torch.Tensor:
        """
        Initialize parameters using Gaussian mixture model.
        This initialization strategy avoids barren plateaus.
        """
        # Parameters: [n_layers, n_qubits, 3] for RX, RY, RZ rotations
        n_params = self.n_layers * self.n_qubits * 3
        
        # Gaussian mixture initialization (mean=0, std=0.1)
        params = torch.randn(n_params) * 0.1
        
        return params.reshape(self.n_layers, self.n_qubits, 3)
    
    def _entanglement_layer(self, wires: list):
        """
        Ring topology entanglement: CNOT between adjacent qubits,
        plus closing CNOT between first and last.
        """
        # Adjacent CNOTs
        for i in range(len(wires) - 1):
            qml.CNOT(wires=[wires[i], wires[i + 1]])
        
        # Closing CNOT for ring topology
        qml.CNOT(wires=[wires[-1], wires[0]])
    
    def _noise_injection(self):
        """Inject depolarizing noise for regularization (RQ3)."""
        if self.use_noise and self.noise_strength > 0:
            for i in range(self.n_qubits):
                qml.DepolarizingChannel(self.noise_strength, wires=i)
    
    def _build_circuit(self, params, x=None):
        """
        Build the quantum circuit.
        
        Args:
            params: Circuit parameters [n_layers, n_qubits, 3]
            x: Input data for encoding (optional)
        """
        wires = range(self.n_qubits)
        
        # Data encoding (if input provided)
        if x is not None:
            # Angle encoding: map input features to rotation angles
            for i in range(min(self.n_qubits, len(x))):
                qml.RX(x[i], wires=i)
                qml.RY(x[i], wires=i)
                qml.RZ(x[i], wires=i)
        else:
            # Initial Hadamard layer for superposition
            for i in wires:
                qml.Hadamard(wires=i)
        
        # Variational layers
        for layer in range(self.n_layers):
            # Single-qubit rotations
            for i in wires:
                qml.RX(params[layer, i, 0], wires=i)
                qml.RY(params[layer, i, 1], wires=i)
                qml.RZ(params[layer, i, 2], wires=i)
            
            # Entangling layer (ring topology)
            self._entanglement_layer(wires)
            
            # Noise injection (for RQ3)
            self._noise_injection()
        
        # Measure all qubits (Pauli Z)
        return [qml.expval(qml.PauliZ(i)) for i in wires]
    
    def get_entanglement_entropy(self) -> float:
        """
        Compute entanglement entropy of the circuit's output state.
        Requires quantum state tomography.
        """
        # This is a placeholder; actual implementation uses tomography
        pass