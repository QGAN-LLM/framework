# Reconstruct quantum state from trained QGAN
python scripts/run_tomography.py --model results/qgan/best_model.pt

# Run compressed sensing tomography
python scripts/run_tomography.py --method compressed_sensing --n-bases 60

# Compute entanglement entropy
python scripts/run_entanglement_analysis.py --state results/tomography/density_matrix.npy