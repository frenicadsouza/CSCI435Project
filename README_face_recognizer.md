# 🔍 Face Recognition Module — Smart Surveillance System

**CSCI435 — Computer Vision Algorithms and Systems**  
**University of Wollongong in Dubai | Spring 2026**  
**Member:** Parul Kashikar (8974299)

---

## What This Module Does

This module handles the **Identity & Access Control** layer of the Smart Surveillance System. It:

- Detects faces in a live video feed or uploaded image
- Compares each detected face against a database of **registered (known) people**
- Labels known faces with their name and confidence score
- Flags **unknown faces** with a red bounding box and dispatches an alert
- Provides a REST API so the main backend can call it
- Provides a Streamlit UI page for live demo and face registration

---

## Folder Structure

```
face_recognition_module/
│
├── face_recognizer.py          ← Core engine (detection + recognition)
├── streamlit_face_page.py      ← Streamlit UI page
├── requirements.txt            ← Dependencies
├── README.md                   ← This file
│
├── api/
│   └── face_api.py             ← FastAPI router (used by main backend)
│
├── models/
│   └── encodings.pkl           ← Auto-generated: saved face encodings
│
└── known_faces/                ← Add photos here to register people
    ├── John_Doe/
    │   ├── photo1.jpg
    │   └── photo2.jpg
    └── Jane_Smith/
        └── photo1.jpg
```

---

## Quick Start

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

> **Note on dlib:** If `face-recognition` fails to install (common on Windows), the module automatically falls back to OpenCV's Haar Cascade detector. Accuracy is lower but it still works.

**Windows dlib fix:**
```bash
pip install cmake
pip install dlib
pip install face-recognition
```

### 2. Register known faces

Create a folder for each person inside `known_faces/`, using underscores for spaces:

```
known_faces/
    John_Doe/
        john1.jpg
        john2.jpg
    Jane_Smith/
        jane1.jpg
```

Then encode them:

```python
from face_recognizer import FaceRecognizer
rec = FaceRecognizer()
rec.encode_known_faces()   # saves encodings.pkl
```

Or use the Streamlit UI (Tab 3 — Register New Face).

### 3. Run standalone webcam test

```bash
python face_recognizer.py
```

Press `Q` to quit.

### 4. Run Streamlit UI only

```bash
streamlit run streamlit_face_page.py
```

### 5. Run as part of the main system

The main `app.py` imports and mounts this module automatically. Just run:

```bash
streamlit run app.py          # frontend
uvicorn main:app --reload     # backend API
```

---

## API Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| GET | `/face/health` | Check module status |
| GET | `/face/known` | List registered people |
| POST | `/face/encode` | Re-encode all known faces |
| POST | `/face/register` | Upload photo to register a new person |
| POST | `/face/identify` | Identify faces in an uploaded image (JSON) |
| POST | `/face/identify/preview` | Returns annotated JPEG image |

---

## How It Works

```
Frame/Image
     │
     ▼
Face Detection
(dlib HOG or OpenCV Haar)
     │
     ▼
128-d Embedding Extraction
(FaceNet via face_recognition library)
     │
     ▼
Distance Comparison
against known_encodings[]
     │
     ├── distance ≤ 0.50  →  KNOWN  (green box + name)
     └── distance > 0.50  →  UNKNOWN (red box + ALERT)
```

**Threshold:** Default `0.50`. Lower = stricter (fewer false accepts). Adjust in `FaceRecognizer(threshold=...)`.

---

## Computer Vision Capabilities Used

- **Face Detection** — OpenCV DNN / dlib HOG detector
- **Face Recognition** — 128-d embedding comparison (FaceNet architecture via dlib)
- **Image Enhancement** — grayscale conversion, resize for speed optimisation
- **Video Processing** — real-time frame-by-frame processing at ≥10 FPS

---

## Performance

| Setting | Speed | Accuracy |
|---------|-------|----------|
| `model='hog'` (default, CPU) | ~15–25 FPS | Good |
| `model='cnn'` (GPU) | ~30+ FPS | Best |
| OpenCV Haar fallback | ~20–30 FPS | Basic |

---

## Limitations & Future Work

- Currently uses cosine/L2 distance — could be improved with a trained SVM classifier on top of embeddings
- No liveness detection (vulnerable to photo spoofing)
- Works best with front-facing, well-lit faces

---

## References

- [face_recognition library](https://github.com/ageitgey/face_recognition) — Adam Geitgey
- [dlib](http://dlib.net/) — Davis King
- [OpenCV](https://opencv.org/)
- FaceNet: Schroff et al., 2015
