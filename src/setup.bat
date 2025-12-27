@echo off
REM Quick Start Script for DRL Project (Windows)
REM This script sets up the environment and runs a test

echo ==============================================
echo DRL Project - Quick Start (Windows)
echo ==============================================

REM Check if in src directory
if not exist "train_baseline.py" (
    echo Please run this script from the src\ directory
    exit /b 1
)

echo.
echo Step 1: Installing dependencies...
pip install -r ..\requirements.txt

echo.
echo Step 2: Creating directory structure...
python -c "import os; dirs = ['../results/baseline', '../results/custom', '../results/extension', '../logs/baseline', '../logs/custom', '../logs/extension', '../plots']; [os.makedirs(d, exist_ok=True) for d in dirs]; print('✓ Directories created')"

echo.
echo ==============================================
echo Setup Complete!
echo ==============================================
echo.
echo You can now run experiments:
echo.
echo Option 1 - Run everything at once:
echo   python run_all.py --all
echo.
echo Option 2 - Run step by step:
echo   python run_all.py --train        # Run all training
echo   python run_all.py --eval         # Run evaluation
echo   python run_all.py --visualize    # Generate plots
echo.
echo Option 3 - Run individual experiments:
echo   python train_baseline.py         # Baseline only
echo   python train_custom_reward.py    # Custom reward only
echo   python train_extension.py        # Extension only
echo.
echo Monitor training with TensorBoard:
echo   tensorboard --logdir ..\logs
echo.
echo ==============================================

pause

