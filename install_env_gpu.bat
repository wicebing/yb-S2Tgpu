@echo off
echo ==========================================================
echo Environment Setup for GPU accelerated Speech-to-Text
echo ==========================================================

echo 1. Uninstalling any CPU-only PyTorch version...
pip uninstall -y torch torchvision torchaudio

echo 2. Installing PyTorch with CUDA 12.4 support...
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu124

echo 3. Installing faster-whisper and dependencies...
pip install faster-whisper

echo ==========================================================
echo Setup Finished. You can now use run_batch.bat
echo ==========================================================
pause
