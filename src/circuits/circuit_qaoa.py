"""
QAOA circuit for portfolio optimization and hyperparameter tuning.
Implements alternating cost and mixer Hamiltonians.
"""

import torch
import pennylane as qml
import numpy as np
from .base_circuit import BaseQuantumCircuit


class QAOACircuit(BaseQuantumCircuit):
    """
    Quantum Approximate Optimization Algorithm circuit.
    Solves combinatorial optimization problems via alternating operators.
    """
    
    def __init__(
        self,
        n_qubits: int = 6,
        n_layers: int = 7,  # Optimal depth from VQR experiments
        cost_hamiltonian: qml.Hamiltonian = None,
        mixer_hamiltonian: qml.Hamiltonian = None,
        device: str = "default.qubit",
        shots: int = 1000,
        seed: int = 42
    ):
        self.cost_hamiltonian = cost_hamiltonian or self._default_cost_hamiltonian()
        self.mixer_hamiltonian = mixer_hamiltonian or self._default_mixer_hamiltonian()
        super().__init__(n_qubits, n_layers, device, shots, seed)
    
    def _default_cost_hamiltonian(self) -> qml.Hamiltonian:
        """Default cost Hamiltonian for portfolio optimization."""
        coeffs = []
        observables = []
        
        # Ising model formulation
        for i in range(self.n_qubits):
            coeffs.append(1.0)
            observables.append(qml.PauliZ(i))
        
        for i in range(self.n_qubits - 1):
            coeffs.append(0.5)
            observables.append(qml.PauliZ(i) @ qml.PauliZ(i + 1))
        
        return qml.Hamiltonian(coeffs, observables)
    
    def _default_mixer_hamiltonian(self) -> qml.Hamiltonian:
        """Default mixer Hamiltonian (X mixer)."""
        coeffs = [1.0] * self.n_qubits
        observables = [qml.PauliX(i) for i in range(self.n_qubits)]
        return qml.Hamiltonian(coeffs, observables)
    
    def _initialize_parameters(self) -> torch.Tensor:
        """
        Initialize QAOA parameters (gammas and betas).
        Returns: [2 * n_layers] parameters
        """
        # Random initialization in [0, 2π] for gammas, [0, π] for betas
        gammas = torch.rand(self.n_layers) * 2 * np.pi
        betas = torch.rand(self.n_layers) * np.pi
        return torch.cat([gammas, betas])
    
    def _build_circuit(self, params):
        """
        Build QAOA circuit with alternating layers.
        
        Args:
            params: Concatenated [gammas, betas] of length 2 * n_layers
        """
        n = len(params) // 2
        gammas = params[:n]
        betas = params[n:]
        
        wires = range(self.n_qubits)
        
        # Initial state: uniform superposition
        for i in wires:
            qml.Hadamard(wires=i)
        
        # Alternating QAOA layers
        for layer in range(self.n_layers):
            # Cost Hamiltonian layer
            qml.ApproxTimeEvolution(self.cost_hamiltonian, gammas[layer], 1)
            
            # Mixer Hamiltonian layer
            qml.ApproxTimeEvolution(self.mixer_hamiltonian, betas[layer], 1)
        
        # Measure expectation value of cost Hamiltonian
        return [qml.expval(self.cost_hamiltonian)]