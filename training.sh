# Run with default configuration (simulator)
python scripts/run_qgan_training.py

# Run with custom configuration
python scripts/run_qgan_training.py --config config/quantum_config.yaml

# Run with IBM Qiskit simulator
python scripts/run_qgan_training.py --backend qiskit.aer

# Run with noise model
python scripts/run_qgan_training.py --noise depolarizing --noise-strength 0.01