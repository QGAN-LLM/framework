# Run QAOA for portfolio optimization
python scripts/run_qaoa_optimization.py --n-assets 6 --risk-aversion 1.0

# Run with warm-start from QGAN distribution
python scripts/run_qaoa_optimization.py --warm-start --qgan-model results/qgan/best_model.pt