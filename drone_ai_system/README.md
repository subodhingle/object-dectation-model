# AI-Based Autonomous Drone System

Complete production-level system for drone detection, face recognition, multi-target tracking, and autonomous control.

## Features

- Real-time drone detection using YOLOv8
- Human face recognition for target identification
- Multi-target tracking using DeepSORT
- PID-based autonomous target following
- MAVLink integration for Pixhawk control
- Swarm drone coordination
- Modular and scalable architecture

## Installation

```bash
pip install -r requirements.txt
```

## Quick Start

```bash
python main.py
```

## Configuration

Edit `config/settings.py` to configure:
- Camera source and resolution
- YOLO model and detection parameters
- PID controller gains
- MAVLink connection
- Swarm settings

## Keyboard Commands

- `Q` - Quit
- `T` - Takeoff
- `L` - Land
- `R` - Reset target

## Project Structure

```
drone_ai_system/
├── config/          # Configuration settings
├── camera/          # Video streaming
├── detection/       # YOLO and face detection
├── tracking/        # DeepSORT and PID control
├── control/         # MAVLink drone control
├── swarm/           # Multi-drone coordination
├── utils/           # Visualization and logging
└── main.py          # Main control program
```

## Hardware Requirements

- Drone with Pixhawk flight controller
- ESP32-CAM or similar camera
- Edge AI processor (Jetson Nano / Raspberry Pi)
- Telemetry radio or WiFi module

## Usage

1. Configure camera source in `config/settings.py`
2. Train or download YOLOv8 model for drone detection
3. Run the system: `python main.py`
4. Optionally connect to flight controller when prompted
5. System will detect, track, and follow targets automatically
