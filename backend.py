"""
app.py — FastAPI Backend for Motion Detection & Background Subtraction
=======================================================================

Part of the Smart Surveillance System (CSCI435 Project)

This FastAPI application provides REST API endpoints for:
  1. Processing uploaded video files for motion detection
  2. Processing uploaded image pairs for change detection
  3. Streaming live webcam feed with real-time motion detection
  4. Comparing different motion detection algorithms

The backend is designed to integrate with the group's frontend web app.

Usage:
  uvicorn app:app --host 0.0.0.0 --port 8000 --reload

API Endpoints:
  POST /detect/video              — Upload and process a video file
  POST /detect/images             — Upload two images for change detection
  GET  /detect/webcam             — Start/stop webcam motion detection stream
  GET  /detect/webcam/stream      — MJPEG stream of webcam with motion detection
  GET  /detect/webcam/full-stream — MJPEG stream with motion detection + face recognition
  POST /detect/compare            — Compare MOG2, KNN, and frame_diff on same video
  GET  /health                    — Health check
"""

import cv2
import numpy as np
import os
import time
import uuid
import threading
from typing import Optional, List

from fastapi import FastAPI, File, UploadFile, Query, HTTPException
from fastapi.responses import StreamingResponse, JSONResponse, FileResponse
from fastapi.middleware.cors import CORSMiddleware

from motion_detection import MotionDetector, process_video, clean_mask, draw_motion_boxes
from facial_recognizer import FaceRecognizer
from weapon_detector import detect_weapon

app = FastAPI(
    title="Smart Surveillance — Motion Detection API",
    description="Background subtraction and motion detection endpoints for CSCI435 project.",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

UPLOAD_DIR = os.path.join(os.path.dirname(__file__), "uploads")
OUTPUT_DIR = os.path.join(os.path.dirname(__file__), "outputs")
os.makedirs(UPLOAD_DIR, exist_ok=True)
os.makedirs(OUTPUT_DIR, exist_ok=True)

_webcam_active = False
_webcam_lock = threading.Lock()
_webcam_detector: Optional[MotionDetector] = None


@app.get("/health")
async def health_check():
    return {"status": "ok", "service": "motion-detection"}


@app.post("/detect/video")
async def detect_motion_in_video(
    file: UploadFile = File(...),
    method: str = Query("mog2", enum=["mog2", "knn", "frame_diff", "adaptive"]),
    min_area: int = Query(500, ge=50, description="Minimum contour area for motion detection"),
):
    allowed_extensions = {".mp4", ".avi", ".mov", ".mkv", ".wmv"}
    ext = os.path.splitext(file.filename)[1].lower()
    if ext not in allowed_extensions:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported file type '{ext}'. Allowed: {allowed_extensions}",
        )

    upload_id = str(uuid.uuid4())[:8]
    input_path = os.path.join(UPLOAD_DIR, f"{upload_id}_input{ext}")
    output_filename = f"{upload_id}_output.avi"
    output_path = os.path.join(OUTPUT_DIR, output_filename)

    with open(input_path, "wb") as f:
        content = await file.read()
        f.write(content)

    try:
        result = process_video(
            input_path=input_path,
            output_path=output_path,
            method=method,
            min_area=min_area,
            display=False,
        )

        weapon_detected = False
        weapon_results = []
        all_weapon_results = []

        cap = cv2.VideoCapture(input_path)
        frame_index = 0
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break
            if frame_index % 10 == 0:
                weapon_results = detect_weapon(frame)
                if len(weapon_results) > 0:
                    weapon_detected = True
                    all_weapon_results.append({
                        "frame": frame_index,
                        "detections": weapon_results,
                    })
            frame_index += 1
        cap.release()

    except FileNotFoundError as e:
        raise HTTPException(status_code=400, detail=str(e))
    finally:
        if os.path.exists(input_path):
            os.remove(input_path)

    return {
        "status": "success",
        "method": method,
        "statistics": result,
        "output_video": output_filename,
        "download_url": f"/detect/video/download/{output_filename}",
        "weapon_detected": weapon_detected,
        "weapon_confidence": weapon_results[0]["confidence"] if weapon_detected else 0,
        "weapon_detections": all_weapon_results,
    }


@app.get("/detect/video/download/{filename}")
async def download_processed_video(filename: str):
    file_path = os.path.join(OUTPUT_DIR, filename)
    if not os.path.exists(file_path):
        raise HTTPException(status_code=404, detail="File not found")
    return FileResponse(
        file_path,
        media_type="video/x-msvideo",
        filename=filename,
    )


@app.post("/detect/images")
async def detect_changes_in_images(
    image1: UploadFile = File(..., description="Reference image (earlier)"),
    image2: UploadFile = File(..., description="Current image (later)"),
    min_area: int = Query(500, ge=50),
):
    img1_bytes = await image1.read()
    img2_bytes = await image2.read()

    nparr1 = np.frombuffer(img1_bytes, np.uint8)
    nparr2 = np.frombuffer(img2_bytes, np.uint8)

    frame1 = cv2.imdecode(nparr1, cv2.IMREAD_COLOR)
    frame2 = cv2.imdecode(nparr2, cv2.IMREAD_COLOR)

    if frame1 is None or frame2 is None:
        raise HTTPException(status_code=400, detail="Could not read one or both images.")

    if frame1.shape != frame2.shape:
        h, w = frame2.shape[:2]
        frame1 = cv2.resize(frame1, (w, h))

    detector = MotionDetector(method='frame_diff', min_area=min_area)
    mask, annotated = detector.process_image_pair(frame1, frame2, annotate=True)
    stats = detector.get_motion_stats(mask)

    weapon_results = detect_weapon(frame2)
    weapon_detected = len(weapon_results) > 0

    _, buffer = cv2.imencode('.jpg', annotated)
    import base64
    annotated_b64 = base64.b64encode(buffer).decode('utf-8')

    _, mask_buffer = cv2.imencode('.jpg', mask)
    mask_b64 = base64.b64encode(mask_buffer).decode('utf-8')

    return {
        "status": "success",
        "statistics": stats,
        "annotated_image": annotated_b64,
        "foreground_mask": mask_b64,
        "weapon_detected": weapon_detected,
        "weapon_confidence": weapon_results[0]["confidence"] if weapon_detected else 0,
        "weapon_detections": weapon_results,
    }


@app.get("/detect/webcam/stream")
async def webcam_stream(
    method: str = Query("mog2", enum=["mog2", "knn", "frame_diff", "adaptive"]),
    min_area: int = Query(500, ge=50),
):
    detector = MotionDetector(method=method, min_area=min_area)

    def generate():
        cap = cv2.VideoCapture(0)
        if not cap.isOpened():
            blank = np.zeros((480, 640, 3), dtype=np.uint8)
            cv2.putText(blank, "Camera not available", (100, 240),
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
            _, buffer = cv2.imencode('.jpg', blank)
            yield (b'--frame\r\n'
                   b'Content-Type: image/jpeg\r\n\r\n' + buffer.tobytes() + b'\r\n')
            return

        frame_index = 0
        weapon_detected = False
        weapon_confidence = 0

        try:
            while True:
                ret, frame = cap.read()
                if not ret:
                    break

                mask, annotated = detector.process_frame(frame)
                stats = detector.get_motion_stats(mask)

                if frame_index % 10 == 0:
                    weapon_results = detect_weapon(frame)
                    if len(weapon_results) > 0:
                        weapon_detected = True
                        weapon_confidence = weapon_results[0]["confidence"]
                    else:
                        weapon_detected = False
                        weapon_confidence = 0

                info_text = (
                    f"Method: {method.upper()} | "
                    f"Motion: {stats['motion_percentage']:.1f}% | "
                    f"Regions: {stats['num_motion_regions']}"
                )
                cv2.putText(annotated, info_text, (10, 30),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)

                if weapon_detected:
                    cv2.putText(
                        annotated,
                        f"WARNING: WEAPON DETECTED ({weapon_confidence:.0%})",
                        (10, 65),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2,
                    )

                _, buffer = cv2.imencode('.jpg', annotated, [cv2.IMWRITE_JPEG_QUALITY, 80])
                yield (b'--frame\r\n'
                       b'Content-Type: image/jpeg\r\n\r\n' + buffer.tobytes() + b'\r\n')

                frame_index += 1
        finally:
            cap.release()

    return StreamingResponse(generate(), media_type="multipart/x-mixed-replace; boundary=frame")


@app.get("/detect/webcam/full-stream")
async def webcam_full_stream(
    method: str = Query("mog2", enum=["mog2", "knn", "frame_diff", "adaptive"]),
    min_area: int = Query(500, ge=50),
):
    detector = MotionDetector(method=method, min_area=min_area)

    recognizer = FaceRecognizer()
    try:
        recognizer.load_known_faces()
    except Exception:
        print("[WARN] No known face database found.")

    def generate():
        cap = cv2.VideoCapture(0)

        if not cap.isOpened():
            blank = np.zeros((480, 640, 3), dtype=np.uint8)
            cv2.putText(blank, "Camera not available", (100, 240),
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
            _, buffer = cv2.imencode(".jpg", blank)
            yield (b"--frame\r\n"
                   b"Content-Type: image/jpeg\r\n\r\n" + buffer.tobytes() + b"\r\n")
            return

        frame_index = 0
        weapon_detected = False
        weapon_confidence = 0

        try:
            while True:
                ret, frame = cap.read()
                if not ret:
                    break

                mask, annotated = detector.process_frame(frame)
                stats = detector.get_motion_stats(mask)

                face_output = recognizer.process_frame(annotated)
                annotated = face_output["frame"]

                if frame_index % 10 == 0:
                    weapon_results = detect_weapon(frame)
                    if len(weapon_results) > 0:
                        weapon_detected = True
                        weapon_confidence = weapon_results[0]["confidence"]
                    else:
                        weapon_detected = False
                        weapon_confidence = 0

                info_text = (
                    f"Motion: {stats['motion_percentage']:.1f}% | "
                    f"Regions: {stats['num_motion_regions']} | "
                    f"Face Recognition: ON"
                )
                cv2.putText(annotated, info_text, (10, 30),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)

                if weapon_detected:
                    cv2.putText(
                        annotated,
                        f"WARNING: WEAPON DETECTED ({weapon_confidence:.0%})",
                        (10, 65),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2,
                    )

                _, buffer = cv2.imencode(".jpg", annotated, [cv2.IMWRITE_JPEG_QUALITY, 80])
                yield (b"--frame\r\n"
                       b"Content-Type: image/jpeg\r\n\r\n" + buffer.tobytes() + b"\r\n")

                frame_index += 1
        finally:
            cap.release()

    return StreamingResponse(generate(), media_type="multipart/x-mixed-replace; boundary=frame")


@app.post("/detect/compare")
async def compare_methods(
    file: UploadFile = File(..., description="Video file to compare methods on"),
    min_area: int = Query(500, ge=50),
):
    ext = os.path.splitext(file.filename)[1].lower()
    allowed = {".mp4", ".avi", ".mov", ".mkv", ".wmv"}
    if ext not in allowed:
        raise HTTPException(status_code=400, detail=f"Unsupported file type '{ext}'.")

    upload_id = str(uuid.uuid4())[:8]
    input_path = os.path.join(UPLOAD_DIR, f"{upload_id}_compare{ext}")

    with open(input_path, "wb") as f:
        content = await file.read()
        f.write(content)

    methods = ['mog2', 'knn', 'frame_diff']
    results = {}

    try:
        for method in methods:
            output_path = os.path.join(OUTPUT_DIR, f"{upload_id}_{method}.avi")
            result = process_video(
                input_path=input_path,
                output_path=output_path,
                method=method,
                min_area=min_area,
                display=False,
            )
            results[method] = {
                "statistics": result,
                "output_video": f"{upload_id}_{method}.avi",
                "download_url": f"/detect/video/download/{upload_id}_{method}.avi",
            }

        weapon_detected = False
        weapon_results = []
        all_weapon_results = []

        cap = cv2.VideoCapture(input_path)
        frame_index = 0
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break
            if frame_index % 10 == 0:
                weapon_results = detect_weapon(frame)
                if len(weapon_results) > 0:
                    weapon_detected = True
                    all_weapon_results.append({
                        "frame": frame_index,
                        "detections": weapon_results,
                    })
            frame_index += 1
        cap.release()

    finally:
        if os.path.exists(input_path):
            os.remove(input_path)

    best_method = min(results, key=lambda m: results[m]["statistics"]["avg_motion_percentage"])

    return {
        "status": "success",
        "comparison": results,
        "recommended_method": best_method,
        "note": "Recommended method has the lowest average motion percentage (least noise). "
                "Choose based on your specific surveillance scenario.",
        "weapon_detected": weapon_detected,
        "weapon_confidence": weapon_results[0]["confidence"] if weapon_detected else 0,
        "weapon_detections": all_weapon_results,
    }


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)