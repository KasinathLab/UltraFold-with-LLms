#!/usr/bin/env bash
set -e

echo "=== Creating Virtual Environment ==="
python3 -m venv .venv

echo "=== Activating Virtual Environment ==="
source .venv/bin/activate

echo "=== Upgrading pip ==="
pip install --upgrade pip

echo "=== Installing PyTorch with CUDA ==="
pip install torch --index-url https://download.pytorch.org/whl/cu121

echo "=== Installing Transformers, Scikit-learn, Numpy ==="
pip install scikit-learn transformers numpy

echo "=== Installing MultiMolecule ==="
pip install multimolecule

echo "=== Verification ==="
python -c "import torch; print('PyTorch version:', torch.__version__); print('CUDA available:', torch.cuda.is_available()); print('Device count:', torch.cuda.device_count())"
python -c "import multimolecule; print('MultiMolecule imported successfully')"

echo "=== Environment Setup Complete ==="
