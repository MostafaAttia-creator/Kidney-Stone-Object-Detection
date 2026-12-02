# 🩺 Kidney Stone Object Detection (YOLO11 + FastAPI)

# 🩺 Kidney Stone Object Detection

![Python](https://img.shields.io/badge/Python-3.12-3776AB?style=for-the-badge&logo=python&logoColor=white)
![OpenCV](https://img.shields.io/badge/OpenCV-Computer%20Vision-5C3EE8?style=for-the-badge&logo=opencv&logoColor=white)
![YOLO11](https://img.shields.io/badge/YOLO11-Object%20Detection-FF6F00?style=for-the-badge)
![FastAPI](https://img.shields.io/badge/FastAPI-Web%20App-009688?style=for-the-badge&logo=fastapi&logoColor=white)

An end-to-end AI system for detecting and localizing **Kidney Stones** in medical scan images using **YOLO11**, served via a **FastAPI** REST API and an interactive web interface.

---

## 📌 Project Overview
This project assists clinicians and researchers in fast, accurate kidney stone detection by providing:
1. **Custom Object Detection Model** trained on medical imaging data (`Tas_Var`).
2. **REST API** built with FastAPI that accepts images and returns stone counts, bounding boxes (`bbox`), confidence scores, and annotated images.
3. **Interactive Web UI** featuring drag-and-drop upload, live confidence threshold adjustment, and instant visual results.

---

## 📊 Model Performance

Trained for **50 epochs** on an **NVIDIA Quadro T1000 (4GB)** and evaluated on the validation set (**123 images**, **325 instances**):

| Metric | Value |
| :--- | :---: |
| **Model** | `YOLO11n` (2.58M parameters) |
| **Best mAP@50** | `75.6%` (`0.7555` @ Epoch 37) |
| **Best mAP@50-95** | `30.5%` (`0.3047` @ Epoch 46) |
| **Precision (`P`)** | `76.9%` (`0.769`) |
| **Recall (`R`)** | `70.8%` (`0.708`) |
| **Inference Speed** | `7.2 ms / image` |

---

## 📁 Project Structure
```text
kidney-stone-detection/
├── configs/
│   └── data.yaml
├── models/
│   └── best.pt
├── src/
│   ├── training/
│   │   └── train.py
│   ├── inference/
│   │   └── predictor.py
│   └── api/
│       ├── main.py
│       └── schemas.py
├── frontend/
│   └── index.html
├── requirements.txt
└── README.md
```

---

## 🚀 Getting Started

1. **Install dependencies:**
```bash
pip install -r requirements.txt
```

2. **Run the API and Web UI:**
```bash
uvicorn src.api.main:app --reload
```

3. **Open in your browser:**
```text
http://127.0.0.1:8000
```

---

## 🔌 API Endpoints
- `GET /` — Serves the web interface.
- `GET /health` — Health check endpoint.
- `POST /predict?conf=0.25` — Accepts an uploaded image and returns JSON detections with a base64-encoded annotated image.
