"""
Abstract base class for all quantum circuits in the QGAN-LLM framework.
Provides common interface for circuit construction, parameter management,
and execution.
"""

from abc import ABC, abstractmethod
from typing import List, Dict, Optional, Tuple, Any
import numpy as np
import pennylane as qml
import torch


class BaseQuantumCircuit(ABC):
    """
    Abstract base class for parameterized quantum circuits.
    
    Attributes:
        n_qubits (int): Number of qubits in the circuit
        n_layers (int): Number of variational layers
        device (str): PennyLane device name
        shots (int): Number of measurement shots
        params (torch.Tensor): Trainable circuit parameters
    """
    
    def __init__(
        self,
        n_qubits: int = 20,
        n_layers: int = 4,
        device: str = "default.qubit",
        shots: int = 1000,
        seed: int = 42
    ):
        self.n_qubits = n_qubits
        self.n_layers = n_layers
        self.device = device
        self.shots = shots
        self.seed = seed
        
        # Set random seed for reproducibility
        np.random.seed(seed)
        torch.manual_seed(seed)
        
        # Initialize parameters
        self.params = self._initialize_parameters()
        
        # Build quantum node
        self.qnode = self._build_qnode()
    
    @abstractmethod
    def _initialize_parameters(self) -> torch.Tensor:
        """Initialize trainable circuit parameters."""
        pass
    
    @abstractmethod
    def _build_circuit(self, params: torch.Tensor, **kwargs) -> List[qml.expval]:
        """
        Build the quantum circuit.
        
        Args:
            params: Circuit parameters
            **kwargs: Additional arguments (encoding values, etc.)
        
        Returns:
            List of expectation values
        """
        pass
    
    def _build_qnode(self):
        """Create PennyLane QNode from circuit definition."""
        @qml.qnode(
            qml.device(self.device, wires=self.n_qubits, shots=self.shots),
            interface="torch",
            diff_method="parameter-shift"
        )
        def qnode(params, **kwargs):
            return self._build_circuit(params, **kwargs)
        return qnode
    
    def forward(self, x: Optional[torch.Tensor] = None, **kwargs) -> torch.Tensor:
        """
        Execute the quantum circuit.
        
        Args:
            x: Input data (if encoding required)
            **kwargs: Additional arguments
        
        Returns:
            Measurement outcomes as torch tensor
        """
        results = self.qnode(self.params, x=x, **kwargs)
        return torch.tensor(results, dtype=torch.float32)
    
    def get_parameter_count(self) -> int:
        """Return the number of trainable parameters."""
        return self.params.numel()
    
    def update_parameters(self, new_params: torch.Tensor):
        """Update circuit parameters."""
        self.params = new_params