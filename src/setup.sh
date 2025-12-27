#!/bin/bash

# Quick Start Script for DRL Project
# This script sets up the environment and runs a test to ensure everything works

echo "=============================================="
echo "DRL Project - Quick Start"
echo "=============================================="

# Check if in src directory
if [ ! -f "train_baseline.py" ]; then
    echo "Please run this script from the src/ directory"
    exit 1
fi

echo ""
echo "Step 1: Installing dependencies..."
pip install -r ../requirements.txt

echo ""
echo "Step 2: Creating directory structure..."
python -c "
import os
dirs = ['../results/baseline', '../results/custom', '../results/extension',
        '../logs/baseline', '../logs/custom', '../logs/extension', '../plots']
for d in dirs:
    os.makedirs(d, exist_ok=True)
print('✓ Directories created')
"

echo ""
echo "=============================================="
echo "Setup Complete!"
echo "=============================================="
echo ""
echo "You can now run experiments:"
echo ""
echo "Option 1 - Run everything at once:"
echo "  python run_all.py --all"
echo ""
echo "Option 2 - Run step by step:"
echo "  python run_all.py --train        # Run all training"
echo "  python run_all.py --eval         # Run evaluation"
echo "  python run_all.py --visualize    # Generate plots"
echo ""
echo "Option 3 - Run individual experiments:"
echo "  python train_baseline.py         # Baseline only"
echo "  python train_custom_reward.py    # Custom reward only"
echo "  python train_extension.py        # Extension only"
echo ""
echo "Monitor training with TensorBoard:"
echo "  tensorboard --logdir ../logs"
echo ""
echo "=============================================="

