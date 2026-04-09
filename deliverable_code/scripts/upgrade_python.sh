#!/bin/bash
# Python 3.13 Upgrade Script for Ubuntu 24.04
# This script installs Python 3.13 and recreates the virtual environment

set -e  # Exit on error

echo "============================================================"
echo "Python 3.13 Upgrade Script"
echo "============================================================"
echo ""

# Check if running on Ubuntu
if [ ! -f /etc/os-release ]; then
    echo "❌ Cannot detect OS. This script is for Ubuntu only."
    exit 1
fi

source /etc/os-release
if [ "$ID" != "ubuntu" ]; then
    echo "❌ This script is designed for Ubuntu. Detected: $ID"
    exit 1
fi

echo "✅ Detected: $PRETTY_NAME"
echo ""

# Check current Python version
echo "Current system Python version:"
python3 --version
echo ""

# Step 1: Add deadsnakes PPA
echo "============================================================"
echo "Step 1: Adding deadsnakes PPA"
echo "============================================================"
echo ""

if ! command -v add-apt-repository &> /dev/null; then
    echo "Installing software-properties-common..."
    sudo apt update
    sudo apt install -y software-properties-common
fi

echo "Adding deadsnakes PPA..."
sudo add-apt-repository -y ppa:deadsnakes/ppa

echo "Updating package list..."
sudo apt update

echo "✅ PPA added successfully"
echo ""

# Step 2: Install Python 3.13
echo "============================================================"
echo "Step 2: Installing Python 3.13"
echo "============================================================"
echo ""

echo "Installing Python 3.13 and dependencies..."
sudo apt install -y python3.13 python3.13-venv python3.13-dev python3.13-full

# Verify installation
if ! command -v python3.13 &> /dev/null; then
    echo "❌ Python 3.13 installation failed"
    exit 1
fi

echo "✅ Python 3.13 installed successfully"
python3.13 --version
echo ""

# Step 3: Install pip for Python 3.13
echo "============================================================"
echo "Step 3: Installing pip for Python 3.13"
echo "============================================================"
echo ""

# Try apt first
if sudo apt install -y python3.13-pip 2>/dev/null; then
    echo "✅ pip installed via apt"
else
    echo "Installing pip via get-pip.py..."
    curl -sS https://bootstrap.pypa.io/get-pip.py -o /tmp/get-pip.py
    python3.13 /tmp/get-pip.py --user
    rm /tmp/get-pip.py
    echo "✅ pip installed successfully"
fi

python3.13 -m pip --version
echo ""

# Step 4: Backup and recreate virtual environment
echo "============================================================"
echo "Step 4: Recreating Virtual Environment"
echo "============================================================"
echo ""

PROJECT_DIR="/home/takahashi/event-driven-ssm-fusion"
cd "$PROJECT_DIR"

# Backup existing venv
if [ -d "venv" ]; then
    BACKUP_NAME="venv.python$(python3 --version 2>&1 | awk '{print $2}').backup"
    echo "Backing up existing venv to: $BACKUP_NAME"
    mv venv "$BACKUP_NAME"
    echo "✅ Backup created"
else
    echo "No existing venv found"
fi

# Create new venv with Python 3.13
echo ""
echo "Creating new virtual environment with Python 3.13..."
python3.13 -m venv venv

echo "✅ Virtual environment created"
echo ""

# Step 5: Install dependencies
echo "============================================================"
echo "Step 5: Installing Project Dependencies"
echo "============================================================"
echo ""

echo "Activating virtual environment..."
source venv/bin/activate

echo "Current Python in venv:"
python --version
echo ""

echo "Upgrading pip, setuptools, and wheel..."
pip install --upgrade pip setuptools wheel

echo ""
echo "Installing project dependencies from requirements.txt..."
pip install -r requirements.txt

echo ""
echo "Installing project in development mode..."
pip install -e .

echo "✅ Dependencies installed"
echo ""

# Step 6: Verify installation
echo "============================================================"
echo "Step 6: Verifying Installation"
echo "============================================================"
echo ""

python scripts/verify_environment.py

echo ""
echo "============================================================"
echo "UPGRADE COMPLETE!"
echo "============================================================"
echo ""
echo "✅ Python 3.13 installed"
echo "✅ Virtual environment recreated"
echo "✅ All dependencies installed"
echo "✅ Environment verified"
echo ""
echo "To use the new environment:"
echo "  source venv/bin/activate"
echo ""
echo "Old venv backed up to: $BACKUP_NAME"
echo "============================================================"
