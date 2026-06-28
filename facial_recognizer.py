from supabase import create_client

SUPABASE_URL = "https://xqaxtgwtvbitbfktbvdc.supabase.co"
SUPABASE_KEY = "sb_publishable_0QYS8O-hzTQj-hSlpKLBqA_M-QVUNY8"
supabase = create_client(SUPABASE_URL, SUPABASE_KEY)
print("[INFO] Supabase connected!")

import cv2
import numpy as np
import os
import pickle
import time
from pathlib import Path
from typing import Optional

# Try to import face_recognition (dlib-based). If unavailable, use
# OpenCV's own face detector + a simple embedder as fallback.
try:
    import face_recognition as fr
    FACE_REC_AVAILABLE = True
    print("[INFO] face_recognition (dlib) loaded.")
except ImportError:
    FACE_REC_AVAILABLE = False
    print("[WARN] face_recognition not found — using OpenCV fallback.")


# Paths
BASE_DIR        = Path(__file__).parent
KNOWN_FACES_DIR = BASE_DIR / "known_faces"
ENCODINGS_PATH  = BASE_DIR / "models" / "encodings.pkl"
HAAR_PATH       = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"

# Colours (BGR for OpenCV drawing)
GREEN  = (0, 255, 0)
RED    = (0, 0, 255)
YELLOW = (0, 255, 255)
WHITE  = (255, 255, 255)
FONT   = cv2.FONT_HERSHEY_SIMPLEX


class FaceRecognizer:
    def __init__(self, threshold: float = 0.50, model: str = "hog"):
        self.threshold   = threshold
        self.model       = model          # only used by dlib backend
        self.known_names: list[str]            = []
        self.known_encodings: list[np.ndarray] = []

        # OpenCV Haar fallback detector
        self._haar = cv2.CascadeClassifier(HAAR_PATH)

        # Alert state avoid spamming alerts
        self._last_alert_time: dict[str, float] = {}
        self._alert_cooldown = 10.0   # seconds between repeated alerts

        ENCODINGS_PATH.parent.mkdir(parents=True, exist_ok=True)
        KNOWN_FACES_DIR.mkdir(parents=True, exist_ok=True)

    # ENCODING

    def encode_known_faces(self) -> None:
        names     = []
        encodings = []

        for person_dir in sorted(KNOWN_FACES_DIR.iterdir()):
            if not person_dir.is_dir():
                continue
            name = person_dir.name.replace("_", " ")
            print(f"[ENCODE] Processing: {name}")

            for img_path in person_dir.iterdir():
                if img_path.suffix.lower() not in {".jpg", ".jpeg", ".png", ".bmp"}:
                    continue

                img_bgr = cv2.imread(str(img_path))
                if img_bgr is None:
                    print(f"  [SKIP] Cannot read {img_path.name}")
                    continue

                encoding = self._encode_face(img_bgr)
                if encoding is None:
                    print(f"  [SKIP] No face found in {img_path.name}")
                    continue

                names.append(name)
                encodings.append(encoding)
                print(f"  [OK]   {img_path.name}")

        self.known_names     = names
        self.known_encodings = encodings

        with open(ENCODINGS_PATH, "wb") as f:
            pickle.dump({"names": names, "encodings": encodings}, f)

        print(f"[ENCODE] Done — {len(names)} face(s) encoded and saved.")

    def load_known_faces(self) -> None:
        """Load pre-computed encodings from disk."""
        if not ENCODINGS_PATH.exists():
            print("[WARN] No encodings file found. Run encode_known_faces() first.")
            return

        with open(ENCODINGS_PATH, "rb") as f:
            data = pickle.load(f)

        self.known_names     = data["names"]
        self.known_encodings = data["encodings"]
        print(f"[LOAD]  {len(self.known_names)} known face(s) loaded.")

    # FRAME PROCESSING

    def process_frame(self, frame_bgr: np.ndarray) -> dict:
        frame    = frame_bgr.copy()
        results  = []
        alerts   = []

        # Detect face locations
        locations = self._detect_faces(frame)

        for (top, right, bottom, left) in locations:
            # Crop face ROI
            face_roi = frame[top:bottom, left:right]
            encoding = self._encode_face(face_roi)

            name, confidence, is_known = "Unknown", 0.0, False

            if encoding is not None and len(self.known_encodings) > 0:
                name, confidence, is_known = self._match_face(encoding)

            # Draw bounding box
            colour   = GREEN if is_known else RED
            label    = f"{name}  ({confidence*100:.0f}%)" if is_known else "UNKNOWN"
            cv2.rectangle(frame, (left, top), (right, bottom), colour, 2)
            cv2.rectangle(frame, (left, bottom - 28), (right, bottom), colour, cv2.FILLED)
            cv2.putText(frame, label, (left + 4, bottom - 8),
                        FONT, 0.55, WHITE, 1, cv2.LINE_AA)

            results.append({
                "name"       : name,
                "confidence" : round(confidence, 3),
                "is_known"   : is_known,
                "bbox"       : (top, right, bottom, left),
            })

            # Alert for unknown faces
            if not is_known:
                alert_msg = self._maybe_alert("unknown_face")
                if alert_msg:
                    alerts.append(alert_msg)

        # Overlay stats
        n_known   = sum(1 for r in results if r["is_known"])
        n_unknown = len(results) - n_known
        status    = f"Faces: {len(results)}  Known: {n_known}  Unknown: {n_unknown}"
        cv2.putText(frame, status, (8, 22), FONT, 0.6, YELLOW, 2, cv2.LINE_AA)

        return {"frame": frame, "results": results, "alerts": alerts}

    # HELPERS

    def _detect_faces(self, frame_bgr: np.ndarray) -> list[tuple]:
        """Return list of (top, right, bottom, left) face locations."""
        if FACE_REC_AVAILABLE:
            rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
            # Resize for speed (detect at half resolution)
            small = cv2.resize(rgb, (0, 0), fx=0.5, fy=0.5)
            locs  = fr.face_locations(small, model=self.model)
            # Scale back up
            return [(t*2, r*2, b*2, l*2) for t, r, b, l in locs]
        else:
            return self._haar_detect(frame_bgr)

    def _haar_detect(self, frame_bgr: np.ndarray) -> list[tuple]:
        gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
    
    # Apply histogram equalization for better detection
        gray = cv2.equalizeHist(gray)
    
        faces = self._haar.detectMultiScale(
            gray,
            scaleFactor=1.1,
            minNeighbors=5,       # was 5 — higher = stricter, fewer false positives
            minSize=(80, 80),     # was (40,40) — ignore small detections like leaves
            maxSize=(400, 400),   # ignore very large detections
            flags=cv2.CASCADE_SCALE_IMAGE
        )
        
        result = []
        for (x, y, w, h) in faces if len(faces) else []:
            # Extra check: face should be roughly square (aspect ratio filter)
            aspect_ratio = w / h
            if 0.75 <= aspect_ratio <= 1.3:   # faces are roughly square
                result.append((y, x + w, y + h, x))
        return result
    def _encode_face(self, img_bgr: np.ndarray) -> Optional[np.ndarray]:
        """Return 128-d face embedding or None if no face found."""
        if FACE_REC_AVAILABLE:
            rgb  = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
            encs = fr.face_encodings(rgb)
            return encs[0] if encs else None
        else:
            # OpenCV fallback: resize to 96x96, flatten as pseudo-embedding
            # NOTE: Not as accurate as dlib — only suitable for demo
            h, w = img_bgr.shape[:2]
            if h == 0 or w == 0:
                return None
            gray   = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
            resized = cv2.resize(gray, (96, 96))
            normed  = resized.astype(np.float32) / 255.0
            return normed.flatten()

    def _match_face(self, encoding: np.ndarray) -> tuple[str, float, bool]:
        """
        Compare encoding to known faces.
        Returns: (name, confidence_0_to_1, is_known)
        """
        if FACE_REC_AVAILABLE:
            distances = fr.face_distance(self.known_encodings, encoding)
        else:
            distances = np.array([
                np.linalg.norm(enc - encoding) for enc in self.known_encodings
            ])

        if len(distances) == 0:
            return "Unknown", 0.0, False

        best_idx  = int(np.argmin(distances))
        best_dist = float(distances[best_idx])

        if best_dist <= self.threshold:
            confidence = max(0.0, 1.0 - best_dist)
            return self.known_names[best_idx], confidence, True
        else:
            return "Unknown", 0.0, False

    def _maybe_alert(self, event_key: str) -> Optional[str]:
        """Rate-limited alerting to avoid spam."""
        now  = time.time()
        last = self._last_alert_time.get(event_key, 0)
        if now - last >= self._alert_cooldown:
            self._last_alert_time[event_key] = now
            ts = time.strftime("%H:%M:%S")
            return f"[ALERT {ts}] UNKNOWN FACE detected — possible unauthorised access!"
        return None


# Standalone test (run this file directly to test with webcam)
if __name__ == "__main__":
    rec = FaceRecognizer(threshold=0.50)

    # Encode known faces (first run only)
    if not ENCODINGS_PATH.exists():
        print("[SETUP] Encoding known faces ...")
        rec.encode_known_faces()
    else:
        rec.load_known_faces()

    cap = cv2.VideoCapture(0)
    print("[INFO] Press Q to quit.")

    while True:
        ret, frame = cap.read()
        if not ret:
            break
        frame = cv2.flip(frame, 1)

        out  = rec.process_frame(frame)
        for alert in out["alerts"]:
            print(alert)

        cv2.imshow("Smart Surveillance — Face Recognition", out["frame"])
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()
