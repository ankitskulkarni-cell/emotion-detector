# Live Emotion Detector 😊

A real-time facial emotion detection app using your webcam. Detects and classifies 7 emotions live with confidence bars.

![Python](https://img.shields.io/badge/Python-3.8+-blue?style=for-the-badge&logo=python)
![OpenCV](https://img.shields.io/badge/OpenCV-Keras-green?style=for-the-badge)

---

## ✨ Features

- Real-time face detection using OpenCV Haar Cascades
- Classifies 7 emotions: Happy, Sad, Angry, Fear, Surprise, Disgust, Neutral
- Live confidence bar chart for each emotion
- FPS counter
- Auto-downloads emotion model on first run (~3MB)

## 😶 Detected Emotions

| Emotion | Color |
|---------|-------|
| 😊 Happy | Green |
| 😞 Sad | Red |
| 😠 Angry | Dark Red |
| 😨 Fear | Purple |
| 😲 Surprise | Cyan |
| 🤢 Disgust | Dark Green |
| 😐 Neutral | Grey |

## 🚀 Getting Started

### Prerequisites
```bash
pip install opencv-python numpy keras tensorflow
```

### Run
```bash
git clone https://github.com/ankitskulkarni-cell/emotion-detector.git
cd emotion-detector
python emotion_detector.py
```

## 🛠️ Tech Stack

- Python 3.8+
- OpenCV
- Keras / TensorFlow
- NumPy

## 📄 License

MIT — free to use and modify.

---

> Made by [@ankitskulkarni-cell](https://github.com/ankitskulkarni-cell)
