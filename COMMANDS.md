# Terminal Commands Reference - Drone AI System

## Environment Setup Commands

### Create Virtual Environment
```bash
python -m venv venv
```

### Activate Virtual Environment (Windows PowerShell)
```powershell
.\venv\Scripts\Activate.ps1
```

### Activate Virtual Environment (Windows CMD)
```cmd
venv\Scripts\activate.bat
```

### Activate Virtual Environment (Linux/Mac)
```bash
source venv/bin/activate
```

### Deactivate Virtual Environment
```bash
deactivate
```

## Package Installation Commands

### Upgrade pip
```bash
python -m pip install --upgrade pip
```

### Install all requirements
```bash
pip install -r drone_ai_system/requirements.txt
```

### Install individual packages
```bash
pip install opencv-python
pip install ultralytics
pip install numpy
pip install face-recognition
pip install deep-sort-realtime
pip install pymavlink
pip install torch torchvision
```

### Install PyTorch with CUDA support
```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118
```

### Install PyTorch CPU only
```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
```

## Running the System

### Run main program
```bash
cd drone_ai_system
python main.py
```

### Run with specific Python version
```bash
python3 main.py
```

## Verification Commands

### Check Python version
```bash
python --version
```

### Check pip version
```bash
pip --version
```

### List installed packages
```bash
pip list
```

### Check specific package
```bash
pip show opencv-python
pip show ultralytics
```

### Verify imports
```bash
python -c "import cv2; print('OpenCV:', cv2.__version__)"
python -c "import torch; print('PyTorch:', torch.__version__)"
python -c "import ultralytics; print('Ultralytics installed')"
```

### Check CUDA availability
```bash
python -c "import torch; print('CUDA available:', torch.cuda.is_available())"
```

## Troubleshooting Commands

### Reinstall package
```bash
pip uninstall opencv-python
pip install opencv-python
```

### Clear pip cache
```bash
pip cache purge
```

### Install with verbose output
```bash
pip install -v opencv-python
```

### Freeze current environment
```bash
pip freeze > installed_packages.txt
```

## Project Management Commands

### Navigate to project
```bash
cd "C:\Users\A\Desktop\object dectation model\drone_ai_system"
```

### List files
```bash
dir          # Windows
ls -la       # Linux/Mac
```

### Create directory
```bash
mkdir data
mkdir logs
```

## Git Commands (Optional)

### Initialize repository
```bash
git init
```

### Add files
```bash
git add .
```

### Commit changes
```bash
git commit -m "Initial commit"
```

### Check status
```bash
git status
```
