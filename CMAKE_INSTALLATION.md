# CMake Installation Guide for Windows

## Problem
The error occurs because CMake is not installed, which is required to build dlib (dependency for face-recognition).

## Solution 1: Install CMake (Recommended)

### Step 1: Download CMake
1. Go to: https://cmake.org/download/
2. Download "Windows x64 Installer" (cmake-3.XX.X-windows-x86_64.msi)

### Step 2: Install CMake
1. Run the downloaded installer
2. **IMPORTANT**: During installation, select "Add CMake to the system PATH for all users"
3. Complete the installation

### Step 3: Verify Installation
Open a NEW terminal window and run:
```powershell
cmake --version
```

### Step 4: Install face-recognition
```powershell
pip install cmake
pip install dlib
pip install face-recognition
```

## Solution 2: Use Pre-built dlib (Easier)

### For Windows users, use pre-built wheel:
```powershell
pip install https://github.com/jloh02/dlib/releases/download/v19.22/dlib-19.22.99-cp313-cp313-win_amd64.whl
pip install face-recognition
```

## Solution 3: Skip Face Recognition (Fastest)

If you don't need face recognition, modify requirements.txt to remove it.
