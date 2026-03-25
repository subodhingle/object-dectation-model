# Installation Guide - Drone AI System

## Prerequisites
- Python 3.8 or higher
- pip package manager
- Git (optional)

## Step 1: Create Virtual Environment

```bash
# Navigate to project directory
cd drone_ai_system

# Create virtual environment
python -m venv venv
```

## Step 2: Activate Virtual Environment

### Windows (PowerShell)
```powershell
.\venv\Scripts\Activate.ps1
```

### Windows (CMD)
```cmd
venv\Scripts\activate.bat
```

### Linux/Mac
```bash
source venv/bin/activate
```

## Step 3: Upgrade pip
```bash
python -m pip install --upgrade pip
```

## Step 4: Install Required Packages
```bash
pip install -r requirements.txt
```

## Step 5: Install Additional Dependencies (if needed)

### For GPU Support (CUDA)
```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118
```

### For CPU Only
```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
```

## Step 6: Download YOLO Model
```bash
# The model will auto-download on first run, or manually:
python -c "from ultralytics import YOLO; YOLO('yolov8n.pt')"
```

## Step 7: Verify Installation
```bash
python -c "import cv2, ultralytics, face_recognition, pymavlink; print('All modules installed successfully!')"
```

## Step 8: Run the System
```bash
python main.py
```

## Troubleshooting

### Issue: face_recognition installation fails
**Solution:** Install CMake and dlib first
```bash
pip install cmake
pip install dlib
pip install face-recognition
```

### Issue: OpenCV import error
**Solution:** Reinstall opencv-python
```bash
pip uninstall opencv-python opencv-python-headless
pip install opencv-python
```

### Issue: CUDA not available
**Solution:** Install CUDA-enabled PyTorch
```bash
pip uninstall torch torchvision
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118
```

### Issue: deep-sort-realtime error
**Solution:** Install from source
```bash
pip install git+https://github.com/levan92/deep_sort_realtime.git
```

## Deactivate Virtual Environment
```bash
deactivate
```

## Complete Installation Script (Windows PowerShell)

```powershell
# Create and activate virtual environment
python -m venv venv
.\venv\Scripts\Activate.ps1

# Upgrade pip
python -m pip install --upgrade pip

# Install all dependencies
pip install -r requirements.txt

# Verify installation
python -c "import cv2, ultralytics; print('Installation successful!')"

# Run the system
python main.py
```

## Complete Installation Script (Linux/Mac)

```bash
# Create and activate virtual environment
python3 -m venv venv
source venv/bin/activate

# Upgrade pip
python -m pip install --upgrade pip

# Install all dependencies
pip install -r requirements.txt

# Verify installation
python -c "import cv2, ultralytics; print('Installation successful!')"

# Run the system
python main.py
```

## Package List

The following packages will be installed:
- opencv-python (Computer vision)
- ultralytics (YOLOv8)
- numpy (Numerical computing)
- face-recognition (Face detection/recognition)
- deep-sort-realtime (Object tracking)
- pymavlink (Drone control)
- torch (Deep learning framework)
- torchvision (Computer vision models)

## System Requirements

**Minimum:**
- CPU: Intel i5 or equivalent
- RAM: 8GB
- Storage: 5GB free space

**Recommended:**
- CPU: Intel i7 or equivalent
- RAM: 16GB
- GPU: NVIDIA GPU with CUDA support
- Storage: 10GB free space
