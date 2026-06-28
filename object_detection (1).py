"""
object_detection.py — Object Detection using Roboflow API
===========================================================

Part of the Smart Surveillance System (CSCI435 Project)

Detects faces/objects in images using the Roboflow hosted inference API.
Processes all images in the test dataset and saves annotated results.

Usage:
    python object_detection.py
"""

import os
import cv2
import time
import base64
import requests
import numpy as np
from pathlib import Path

# Configuration

ROBOFLOW_API_KEY  = "6TlLOmftgMpHFH8alEMX"
PROJECT_NAME      = "face-detection-vswnd"
MODEL_VERSION     = 8  

DATASET_PATH      = r"C:\Users\vritt\Downloads\CSCI435 Project Code\face-detection.v15i.yolov8 (1)\test\images"
OUTPUT_FOLDER     = r"C:\Users\vritt\Downloads\CSCI435 Project Code\detection_results"
CONFIDENCE        = 40
OVERLAP           = 30

os.makedirs(OUTPUT_FOLDER, exist_ok=True)


# Roboflow API

def get_predictions(image_path: str) -> dict:
    """Send image to Roboflow hosted inference API and get predictions."""
    with open(image_path, "rb") as f:
        image_data = base64.b64encode(f.read()).decode("utf-8")

    url = f"https://detect.roboflow.com/{PROJECT_NAME}/{MODEL_VERSION}"

    params = {
        "api_key"   : ROBOFLOW_API_KEY,
        "confidence": CONFIDENCE,
        "overlap"   : OVERLAP,
    }

    response = requests.post(
        url,
        params=params,
        data=image_data,
        headers={"Content-Type": "application/x-www-form-urlencoded"},
    )

    if response.status_code != 200:
        raise Exception(f"API error {response.status_code}: {response.text}")

    return response.json()


# Helper functions

def localize(predictions: dict, shape: tuple) -> list:
    """Convert Roboflow predictions to bounding box format."""
    height, width = shape[:2]
    boxes = []

    for pred in predictions.get("predictions", []):
        x_c = pred.get("x", 0)
        y_c = pred.get("y", 0)
        w   = pred.get("width", 0)
        h   = pred.get("height", 0)

        x1 = int(max(0, x_c - w / 2))
        y1 = int(max(0, y_c - h / 2))
        x2 = int(min(width,  x_c + w / 2))
        y2 = int(min(height, y_c + h / 2))

        boxes.append({
            "class"     : pred.get("class", "unknown"),
            "confidence": pred.get("confidence", 0),
            "bbox"      : (x1, y1, x2, y2),
        })

    return boxes


def nms(boxes: list, threshold: float = 0.5) -> list:
    """Non-Maximum Suppression to remove duplicate boxes."""
    def iou(b1, b2):
        x1 = max(b1[0], b2[0])
        y1 = max(b1[1], b2[1])
        x2 = min(b1[2], b2[2])
        y2 = min(b1[3], b2[3])

        if x2 < x1 or y2 < y1:
            return 0

        inter = (x2 - x1) * (y2 - y1)
        area1 = (b1[2] - b1[0]) * (b1[3] - b1[1])
        area2 = (b2[2] - b2[0]) * (b2[3] - b2[1])
        union = area1 + area2 - inter

        return inter / union if union > 0 else 0

    sorted_boxes = sorted(boxes, key=lambda x: x["confidence"], reverse=True)
    final = []

    for box in sorted_boxes:
        if not any(iou(box["bbox"], fb["bbox"]) > threshold for fb in final):
            final.append(box)

    return final


def draw_boxes(image_bgr: np.ndarray, boxes: list, output_path: str):
    """Draw bounding boxes on image and save."""
    img = image_bgr.copy()

    for box in boxes:
        x1, y1, x2, y2 = box["bbox"]
        conf  = box["confidence"]
        label = f"{box['class']} {conf:.0%}"

        cv2.rectangle(img, (x1, y1), (x2, y2), (0, 255, 0), 2)
        cv2.putText(img, label, (x1, y1 - 5),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)

    cv2.imwrite(output_path, img)



# Main processing loop

def run_detection(
    dataset_path: str = DATASET_PATH,
    output_folder: str = OUTPUT_FOLDER,
    max_images: int = None,
    delay: float = 0.3,
) -> dict:
    """Run object detection on all images in dataset."""
    image_files = (
        sorted(Path(dataset_path).glob("*.jpg")) +
        sorted(Path(dataset_path).glob("*.png")) +
        sorted(Path(dataset_path).glob("*.jpeg"))
    )

    if max_images:
        image_files = image_files[:max_images]

    print(f"Found {len(image_files)} images")
    print(f"Using model: {PROJECT_NAME} v{MODEL_VERSION}")
    print(f"Confidence threshold: {CONFIDENCE}%\n")

    results    = {}
    total_dets = 0
    failed     = []

    for idx, img_path in enumerate(image_files, 1):
        try:
            print(f"[{idx}/{len(image_files)}] {img_path.name}", end=" ")

            img_bgr = cv2.imread(str(img_path))
            if img_bgr is None:
                raise ValueError("Cannot read image")

            preds       = get_predictions(str(img_path))
            boxes       = localize(preds, img_bgr.shape)
            final_boxes = nms(boxes)

            out_file = os.path.join(output_folder, f"{img_path.stem}_detected.jpg")
            draw_boxes(img_bgr, final_boxes, out_file)

            results[img_path.name] = {
                "detections" : len(final_boxes),
                "classes"    : [b["class"] for b in final_boxes],
                "confidences": [b["confidence"] for b in final_boxes],
            }

            total_dets += len(final_boxes)
            print(f"Found: {len(final_boxes)}")
            time.sleep(delay)

        except Exception as e:
            print(f"Error: {e}")
            failed.append(img_path.name)

    # Summary
    print("\n" + "=" * 50)
    print("SUMMARY")
    print("=" * 50)
    print(f"Total images     : {len(image_files)}")
    print(f"Processed        : {len(results)}")
    print(f"Failed           : {len(failed)}")
    print(f"Total detections : {total_dets}")

    if results:
        avg      = total_dets / len(results)
        detected = sum(1 for r in results.values() if r["detections"] > 0)
        accuracy = detected / len(results) * 100
        print(f"Avg per image    : {avg:.2f}")
        print(f"Detection rate   : {detected}/{len(results)} ({accuracy:.1f}%)")

    print(f"\nResults saved to : {output_folder}")
    print("=" * 50)

    return {
        "total_images"     : len(image_files),
        "total_detections" : total_dets,
        "failed"           : failed,
        "results"          : results,
    }


if __name__ == "__main__":
    summary = run_detection(max_images=50)  # test 50 first, remove limit for all
