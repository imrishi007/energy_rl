# Reproducibility wrapper (Windows / PowerShell).
# Trains all methods x 5 seeds, writes results/comparison.*, figures and report.
$ErrorActionPreference = "Stop"
python scripts/run_all.py
