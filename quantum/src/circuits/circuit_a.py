"""
Circuit A: Moderate-entanglement quantum circuit for QGAN generator (baseline).
Features linear entanglement topology.
"""

import torch
import pennylane as qml
import numpy as np
from .base_circuit import BaseQuantumCircuit


class CircuitA(BaseQuantumCircuit):
    """
    Moderate-entanglement circuit with linear topology.
    Used as baseline for comparing entanglement effects (RQ2).
    """
    
    def __init__(
        self,
        n_qubits: int = 20,
        n_layers: int = 4,
        device: str = "default.qubit",
        shots: int = 1000,
        seed: int = 42
    ):
        super().__init__(n_qubits, n_layers, device, shots, seed)
    
    def _initialize_parameters(self) -> torch.Tensor:
        """Initialize parameters with uniform distribution."""
        n_params = self.n_layers * self.n_qubits * 3
        params = torch.randn(n_params) * 0.1
        return params.reshape(self.n_layers, self.n_qubits, 3)
    
    def _entanglement_layer(self, wires: list):
        """Linear entanglement: CNOT between adjacent qubits only."""
        for i in range(len(wires) - 1):
            qml.CNOT(wires=[wires[i], wires[i + 1]])
    
    def _build_circuit(self, params, x=None):
        """Build the quantum circuit with linear entanglement."""
        wires = range(self.n_qubits)
        
        # Data encoding
        if x is not None:
            for i in range(min(self.n_qubits, len(x))):
                qml.RX(x[i], wires=i)
                qml.RY(x[i], wires=i)
        else:
            for i in wires:
                qml.Hadamard(wires=i)
        
        # Variational layers
        for layer in range(self.n_layers):
            for i in wires:
                qml.RX(params[layer, i, 0], wires=i)
                qml.RY(params[layer, i, 1], wires=i)
                qml.RZ(params[layer, i, 2], wires=i)
            
            self._entanglement_layer(wires)
        
        return [qml.expval(qml.PauliZ(i)) for i in wires]