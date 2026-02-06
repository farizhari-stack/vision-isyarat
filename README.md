# 🖐️ Sign Language Recognition to Speech System

<div align="center">

![Python](https://img.shields.io/badge/Python-3.8+-blue.svg)
![MediaPipe](https://img.shields.io/badge/MediaPipe-Vision-green.svg)
![OpenCV](https://img.shields.io/badge/OpenCV-Computer%20Vision-red.svg)
![License](https://img.shields.io/badge/license-MIT-blue.svg)

**Translate Hand Gestures and Sign Language into Speech in Real-Time**

</div>

---

## 📖 About The Project

This project is an advanced computer vision application designed to bridge the communication gap for individuals with speech and hearing disabilities. Using **MediaPipe** for hand tracking and **OpenCV** for image processing, the system detects hand gestures and standard American Sign Language (ASL) methodology to immediately convert them into spoken words via a Text-to-Speech (TTS) engine.

It works completely offline and provides visual feedback to the user, making it an excellent tool for learning sign language or facilitating basic communication.

## 🚀 Key Features

- **Real-time Hand Detection**: High-performance hand tracking using MediaPipe.
- **Alphabet Recognition (A-Z)**: Support for finger-spelling using ASL rules.
- **Gesture Shortcuts**: Pre-defined gestures for common phrases (e.g., "Hello", "Yes", "No").
- **Text-to-Speech (TTS)**: Instant voice output for recognized signs.
- **Visual Feedback**: HUD overlay showing detection status and confidence.
- **Customizable**: Easy to add new custom gestures via JSON configuration.

## 📁 Project Structure

```bash
vision-isyarat/
├── main.py                    # Application Entry Point
├── requirements.txt           # Dependencies
├── README.md                  # Documentation
│
├── src/                       # Source Modules
│   ├── hand_detector.py       # Wrapper for MediaPipe Hand Tracking
│   ├── gesture_recognizer.py  # Recognition Logic (ML + Heuristics)
│   └── speech_engine.py       # Text-to-Speech Handler
│
└── data/
    └── gestures/
        └── gesture_mapping.json # Configuration for Custom Gestures
```

## 🛠️ Installation

1.  **Clone the repository** (or download code):
    ```bash
    git clone https://github.com/yourusername/vision-isyarat.git
    cd vision-isyarat
    ```

2.  **Install dependencies**:
    ```bash
    pip install -r requirements.txt
    ```

3.  **Run the application**:
    ```bash
    python main.py
    ```

## 🤚 Gesture Guide

### Bahasa Isyarat (Alphabet A-Z)
The system is designed to recognize the Standard Sign Language Alphabet. Position your hand clearly in front of the camera.

| Letter | Description |
|--------|-------------|
| **A** | Fist with thumb against the side of the index finger. |
| **B** | Open palm, fingers together, thumb tucked in. |
| **C** | Hand forming a 'C' shape. |
| **D** | Index finger pointing up, others touching thumb tip. |
| **E** | All fingers curled, tips touching the thumb. |
| **F** | Index and thumb tips touching (Circle), other 3 fingers up. |
| **I** | Pinky finger up, others curled. |
| **L** | Thumb and Index extended forming 'L'. |
| **O** | Fingertips all touching thumb (Circle). |
| **U** | Index and Middle fingers up and together. |
| **V** | Index and Middle fingers up and separated ('V' shape). |
| **W** | Index, Middle, and Ring fingers up. |
| **Y** | Thumb and Pinky extended (Shaka sign). |

*Note: Recognition relies on geometric rules. Ensure good lighting and hand positioning for best results.*

## ⌨️ Controls

| Key | Action |
|-----|--------|
| `Q` | **Quit** Application |
| `R` | **Reset** Last Gesture Memory |
| `S` | Toggle **Speech** (Mute/Unmute) |
| `V` | Change Voice / Language |
| `+ / -` | Adjust Speech Speed |

## 🤝 Contributing

Contributions are what make the open source community such an amazing place to learn, inspire, and create. Any contributions you make are **greatly appreciated**.

1. Fork the Project
2. Create your Feature Branch (`git checkout -b feature/AmazingFeature`)
3. Commit your Changes (`git commit -m 'Add some AmazingFeature'`)
4. Push to the Branch (`git push origin feature/AmazingFeature`)
5. Open a Pull Request

---
<div align="center">
    <b>Vision Isyarat</b> - Empowering Communication through Technology
</div>
