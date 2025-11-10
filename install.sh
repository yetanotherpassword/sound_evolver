#!/bin/bash
#
# Installation script for Sound Evolution
#

set -e

echo "=========================================="
echo "Sound Evolution - Installation"
echo "=========================================="
echo ""

# Check Python version
PYTHON_VERSION=$(python3 --version 2>&1)
echo "Python: $PYTHON_VERSION"
echo ""

# Check if pip is installed
if ! command -v pip3 &> /dev/null; then
    echo "ERROR: pip3 not found. Installing..."
    sudo apt-get update
    sudo apt-get install -y python3-pip
fi

# Install system dependencies for audio processing
echo "Installing system dependencies..."
sudo apt-get update
sudo apt-get install -y \
    ffmpeg \
    libsndfile1 \
    libsndfile1-dev \
    libasound2-dev \
    portaudio19-dev

# Install Python dependencies
echo ""
echo "Installing Python dependencies..."
pip3 install --upgrade pip
pip3 install -r requirements.txt

# Test imports
echo ""
echo "Testing installation..."
python3 << 'EOF'
import torch
import librosa
import soundfile as sf
import numpy as np
from scipy import signal

print(f"✓ PyTorch version: {torch.__version__}")
print(f"✓ librosa version: {librosa.__version__}")
print(f"✓ soundfile version: {sf.__version__}")
print(f"✓ NumPy version: {np.__version__}")

if torch.cuda.is_available():
    print(f"✓ CUDA available: {torch.cuda.get_device_name(0)}")
else:
    print("ℹ CUDA not available (CPU only)")

print("\nAll dependencies installed successfully!")
EOF

# Make scripts executable
chmod +x sound_evolver.py

# Create output directory
mkdir -p evolved_sounds

echo ""
echo "=========================================="
echo "Installation Complete!"
echo "=========================================="
echo ""
echo "Quick Start:"
echo "  python3 sound_evolver.py input.wav"
echo ""
echo "For more options:"
echo "  python3 sound_evolver.py --help"
echo ""
