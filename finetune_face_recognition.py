"""
finetune_face_recognition.py — Hyperparameter Fine-Tuning for Face Recognition


Part of the Smart Surveillance System (CSCI435 Project)
University of Wollongong in Dubai | Spring 2026

This script systematically searches for the optimal configuration of the
FaceRecognizer module by sweeping key hyperparameters and recording accuracy,
FPS, and latency for each combination.

Hyperparameters Tuned:
    1. Recognition threshold (distance cutoff: 0.35 → 0.70)
    2. Detection model        ("hog" vs "cnn")
    3. Image resize scale     (0.25, 0.50, 0.75, 1.00)
    4. CLAHE clip limit       (1.0, 2.0, 3.0, 4.0) — image enhancement
    5. Canny thresholds       (low / high pairs) — edge detection
    6. HOG detection scale    (1.03, 1.05, 1.07) — people detection in violence module

Results are written to:
    finetune_outputs/finetune_summary.csv
    finetune_outputs/finetune_*.png  (charts for each sweep)

Usage:
    python finetune_face_recognition.py
    python finetune_face_recognition.py --dataset_dir /path/to/dataset
    python finetune_face_recognition.py --skip_download --quick

Requirements:
    pip install opencv-python scikit-image scikit-learn matplotlib pandas roboflow
"""

import os
import sys
import csv
import time
import argparse
import warnings
import numpy as np
import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path

warnings.filterwarnings("ignore")

#  optional imports 
try:
    import face_recognition as fr
    FR_AVAILABLE = True
    print("[INFO] face_recognition (dlib) loaded successfully.")
except ImportError:
    FR_AVAILABLE = False
    print("[WARN] face_recognition not found — some sweeps will be skipped.")

try:
    import pandas as pd
    PD_AVAILABLE = True
except ImportError:
    PD_AVAILABLE = False
    print("[WARN] pandas not found — CSV will still be written via csv module.")

# Force Haar fallback for sweeps that don't need dlib
HAAR_PATH = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
haar = cv2.CascadeClassifier(HAAR_PATH)


# CONFIGURATION


ROBOFLOW_API_KEY   = "S7xh9XQBFixeprFQ2RTB"
ROBOFLOW_WORKSPACE = "wayupuk-sommuang"
ROBOFLOW_PROJECT   = "face-detection-vswnd"
ROBOFLOW_VERSION   = 15

OUTPUT_DIR = "finetune_outputs"
os.makedirs(OUTPUT_DIR, exist_ok=True)

FONT      = cv2.FONT_HERSHEY_SIMPLEX

PASS_COLOR = "\033[92m"
FAIL_COLOR = "\033[91m"
RESET      = "\033[0m"


# HELPERS


def get_image_files(folder: str, exts=None):
    if exts is None:
        exts = {".jpg", ".jpeg", ".png", ".bmp"}
    if not os.path.exists(folder):
        return []
    return sorted([
        os.path.join(folder, f)
        for f in os.listdir(folder)
        if Path(f).suffix.lower() in exts
    ])


def save_fig(name: str):
    path = os.path.join(OUTPUT_DIR, name)
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"   Saved → {path}")


def write_csv(rows: list, fieldnames: list, filename: str):
    path = os.path.join(OUTPUT_DIR, filename)
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    print(f"   CSV  → {path}")


def print_header(title: str):
    line = "─" * 65
    print(f"\n{line}")
    print(f"  {title}")
    print(line)



# DATASET


def download_dataset(skip: bool = False, dataset_dir: str = None) -> str:
    """Download or locate the dataset."""
    if dataset_dir:
        print(f"[INFO] Using provided dataset path: {dataset_dir}")
        return dataset_dir

    if skip:
        candidates = [
            "face-detection-vswnd",
            "face_detection_dataset",
            "dataset",
            "face-detection.v15i.yolov8",
        ]
        for c in candidates:
            if os.path.isdir(c):
                print(f"[INFO] Using existing dataset at: {c}")
                return c
        print("[ERROR] --skip_download was set but no local dataset was found.")
        sys.exit(1)

    try:
        from roboflow import Roboflow
    except ImportError:
        print("[ERROR] roboflow not installed. Run: pip install roboflow")
        sys.exit(1)

    rf      = Roboflow(api_key=ROBOFLOW_API_KEY)
    project = rf.workspace(ROBOFLOW_WORKSPACE).project(ROBOFLOW_PROJECT)
    dataset = project.version(ROBOFLOW_VERSION).download("yolov8")
    print(f"[INFO] Dataset downloaded to: {dataset.location}")
    return dataset.location


# SWEEP 1 — Recognition Distance Threshold (Uses Haar if dlib not available)


def sweep_threshold(test_imgs: list, known_encodings: list, known_names: list,
                    thresholds=None, sample: int = 60):
    """Sweep recognition distance thresholds."""
    print_header("SWEEP 1 — Recognition Distance Threshold")

    if not FR_AVAILABLE:
        print("   [SKIP] face_recognition not available. Use Haar fallback.")
        return []

    if thresholds is None:
        thresholds = [0.35, 0.40, 0.45, 0.50, 0.55, 0.60, 0.65, 0.70]

    rows = []
    imgs_s = test_imgs[:min(sample, len(test_imgs))]

    for threshold in thresholds:
        tp = fp = fn = tn = 0

        for img_path in imgs_s:
            img = cv2.imread(img_path)
            if img is None:
                continue

            rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            locs = fr.face_locations(rgb, model="hog")
            encs = fr.face_encodings(rgb, locs)

            for enc in encs:
                if len(known_encodings) == 0:
                    fn += 1
                    continue
                distances = fr.face_distance(known_encodings, enc)
                best_dist = float(np.min(distances))

                if best_dist <= threshold:
                    if len(known_names) > 0:
                        tp += 1
                    else:
                        fp += 1
                else:
                    fn += 1

        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (2 * precision * recall / (precision + recall)
              if (precision + recall) > 0 else 0.0)

        row = {
            "threshold": threshold,
            "TP": tp, "FP": fp, "FN": fn,
            "precision": round(precision, 4),
            "recall": round(recall, 4),
            "f1": round(f1, 4),
        }
        rows.append(row)
        print(f"   threshold={threshold:.2f}  "
              f"P={precision*100:.1f}%  R={recall*100:.1f}%  F1={f1*100:.1f}%")

    if rows:
        best = max(rows, key=lambda r: r["f1"])
        print(f"\n   ★ Best threshold : {best['threshold']}  "
              f"(F1={best['f1']*100:.1f}%)")

        t_vals = [r["threshold"] for r in rows]
        f1_vals = [r["f1"] * 100 for r in rows]
        p_vals = [r["precision"] * 100 for r in rows]
        r_vals = [r["recall"] * 100 for r in rows]

        plt.figure(figsize=(9, 5))
        plt.plot(t_vals, f1_vals, "o-", color="purple", label="F1 Score")
        plt.plot(t_vals, p_vals, "s--", color="steelblue", label="Precision")
        plt.plot(t_vals, r_vals, "^--", color="coral", label="Recall")
        plt.axvline(best["threshold"], color="green", linestyle=":",
                    label=f"Best threshold = {best['threshold']}")
        plt.xlabel("Recognition Threshold")
        plt.ylabel("Score (%)")
        plt.title("Recognition Performance vs Distance Threshold")
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        save_fig("sweep1_threshold.png")

    write_csv(rows, ["threshold", "TP", "FP", "FN", "precision", "recall", "f1"],
              "sweep1_threshold.csv")
    return rows



# SWEEP 2 — Image Resize Scale vs Speed (Uses Haar for detection)


def sweep_resize_scale(test_imgs: list, scales=None, sample: int = 40):
    """Evaluate detection accuracy and FPS at different resize scales using Haar."""
    print_header("SWEEP 2 — Image Resize Scale vs Speed & Accuracy")

    if scales is None:
        scales = [0.25, 0.50, 0.75, 1.00]

    rows = []
    imgs_s = test_imgs[:min(sample, len(test_imgs))]

    for scale in scales:
        times, detected, total = [], 0, 0

        for img_path in imgs_s:
            img = cv2.imread(img_path)
            if img is None:
                continue
            total += 1

            t0 = time.time()
            # Resize image
            small = cv2.resize(img, (0, 0), fx=scale, fy=scale)
            gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
            faces = haar.detectMultiScale(gray, 1.1, 5, minSize=(20, 20))
            # Scale back
            inv = 1.0 / scale
            faces_scaled = [(int(x*inv), int(y*inv), int(w*inv), int(h*inv))
                            for (x, y, w, h) in faces]
            times.append(time.time() - t0)

            if len(faces_scaled) > 0:
                detected += 1

        avg_ms = float(np.mean(times)) * 1000 if times else 0.0
        fps = 1000.0 / avg_ms if avg_ms > 0 else 0.0
        det_rate = detected / total * 100 if total > 0 else 0.0

        row = {
            "scale": scale,
            "avg_ms": round(avg_ms, 2),
            "fps": round(fps, 2),
            "detection_rate": round(det_rate, 2),
        }
        rows.append(row)
        print(f"   scale={scale:.2f}  avg={avg_ms:.1f}ms  "
              f"FPS={fps:.1f}  detection={det_rate:.1f}%")

    if rows:
        best_fps = max(rows, key=lambda r: r["fps"])
        best_det = max(rows, key=lambda r: r["detection_rate"])
        print(f"\n   ★ Best FPS          : scale={best_fps['scale']}  "
              f"({best_fps['fps']:.1f} FPS)")
        print(f"   ★ Best Detection    : scale={best_det['scale']}  "
              f"({best_det['detection_rate']:.1f}%)")

        fig, ax1 = plt.subplots(figsize=(9, 5))
        ax2 = ax1.twinx()
        x = [r["scale"] for r in rows]
        ax1.plot(x, [r["fps"] for r in rows], "o-", color="steelblue", label="FPS")
        ax2.plot(x, [r["detection_rate"] for r in rows], "s--", color="coral",
                 label="Detection Rate (%)")
        ax1.set_xlabel("Resize Scale")
        ax1.set_ylabel("FPS", color="steelblue")
        ax2.set_ylabel("Detection Rate (%)", color="coral")
        ax1.set_title("Resize Scale vs FPS and Detection Accuracy (Haar)")
        lines1, labels1 = ax1.get_legend_handles_labels()
        lines2, labels2 = ax2.get_legend_handles_labels()
        ax1.legend(lines1 + lines2, labels1 + labels2, loc="center left")
        plt.tight_layout()
        save_fig("sweep2_resize_scale.png")

    write_csv(rows, ["scale", "avg_ms", "fps", "detection_rate"],
              "sweep2_resize_scale.csv")
    return rows



# SWEEP 3 — CLAHE clip limit (image enhancement quality)


def sweep_clahe(test_imgs: list, clip_limits=None, tile_size=(8, 8),
                sample: int = 40):
    """Sweep CLAHE clip limits to find the best enhancement quality."""
    print_header("SWEEP 3 — CLAHE Clip Limit (Image Enhancement)")

    if clip_limits is None:
        clip_limits = [0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0]

    rows = []
    imgs_s = test_imgs[:min(sample, len(test_imgs))]

    for clip in clip_limits:
        detected, total = 0, 0
        psnr_scores = []

        for img_path in imgs_s:
            img = cv2.imread(img_path)
            if img is None:
                continue
            total += 1

            # Apply CLAHE
            yuv = cv2.cvtColor(img, cv2.COLOR_BGR2YUV)
            clahe = cv2.createCLAHE(clipLimit=clip, tileGridSize=tile_size)
            yuv[:, :, 0] = clahe.apply(yuv[:, :, 0])
            enhanced = cv2.cvtColor(yuv, cv2.COLOR_YUV2BGR)

            # Detect faces on enhanced image
            gray = cv2.cvtColor(enhanced, cv2.COLOR_BGR2GRAY)
            faces = haar.detectMultiScale(gray, 1.1, 5, minSize=(30, 30))
            if len(faces) > 0:
                detected += 1

            # PSNR
            orig_gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            enh_gray = cv2.cvtColor(enhanced, cv2.COLOR_BGR2GRAY)
            diff = orig_gray.astype(np.float64) - enh_gray.astype(np.float64)
            mse = np.mean(diff ** 2)
            if mse > 0:
                psnr = 10 * np.log10((255 ** 2) / mse)
                psnr_scores.append(psnr)

        det_rate = detected / total * 100 if total > 0 else 0.0
        avg_psnr = float(np.mean(psnr_scores)) if psnr_scores else 0.0

        row = {
            "clip_limit": clip,
            "detection_rate": round(det_rate, 2),
            "avg_psnr_db": round(avg_psnr, 3),
        }
        rows.append(row)
        print(f"   clipLimit={clip:.1f}  detection={det_rate:.1f}%  "
              f"avg_PSNR={avg_psnr:.2f} dB")

    if rows:
        best = max(rows, key=lambda r: r["detection_rate"])
        print(f"\n   ★ Best clip limit : {best['clip_limit']}  "
              f"({best['detection_rate']:.1f}% detection)")

        fig, ax1 = plt.subplots(figsize=(9, 5))
        ax2 = ax1.twinx()
        x = [r["clip_limit"] for r in rows]
        ax1.plot(x, [r["detection_rate"] for r in rows], "o-", color="steelblue",
                 label="Detection Rate (%)")
        ax2.plot(x, [r["avg_psnr_db"] for r in rows], "s--", color="darkorange",
                 label="Avg PSNR (dB)")
        ax1.set_xlabel("CLAHE Clip Limit")
        ax1.set_ylabel("Detection Rate (%)", color="steelblue")
        ax2.set_ylabel("Avg PSNR (dB)", color="darkorange")
        ax1.set_title("CLAHE Clip Limit vs Detection Rate & Image Quality")
        lines1, labels1 = ax1.get_legend_handles_labels()
        lines2, labels2 = ax2.get_legend_handles_labels()
        ax1.legend(lines1 + lines2, labels1 + labels2)
        plt.tight_layout()
        save_fig("sweep3_clahe_clip.png")

    write_csv(rows, ["clip_limit", "detection_rate", "avg_psnr_db"],
              "sweep3_clahe.csv")
    return rows



# SWEEP 4 — Canny Edge Detection Thresholds


def sweep_canny(test_imgs: list, threshold_pairs=None, sample: int = 30):
    """Sweep Canny threshold pairs to find the best edge density window."""
    print_header("SWEEP 4 — Canny Edge Detection Thresholds")

    if threshold_pairs is None:
        threshold_pairs = [
            (30, 90), (40, 120), (50, 150), (60, 180),
            (80, 200), (100, 200), (100, 250),
        ]

    imgs_s = test_imgs[:min(sample, len(test_imgs))]
    rows = []

    for (low, high) in threshold_pairs:
        densities = []

        for img_path in imgs_s:
            img = cv2.imread(img_path)
            if img is None:
                continue
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            blurred = cv2.GaussianBlur(gray, (5, 5), 0)
            edges = cv2.Canny(blurred, low, high)
            density = np.sum(edges > 0) / edges.size * 100
            densities.append(density)

        avg_density = float(np.mean(densities)) if densities else 0.0
        in_target = (2 <= avg_density <= 30)

        row = {
            "low": low,
            "high": high,
            "pair": f"({low},{high})",
            "avg_density": round(avg_density, 3),
            "in_target": in_target,
        }
        rows.append(row)
        flag = "✓" if in_target else "✗"
        print(f"   Canny({low:>3},{high:>3})  "
              f"avg_density={avg_density:.2f}%  target_2–30%={flag}")

    if rows:
        best = [r for r in rows if r["in_target"]]
        if best:
            print(f"\n   ★ Configs in target range (2–30%):")
            for r in best:
                print(f"     Canny({r['low']},{r['high']})  density={r['avg_density']:.2f}%")

        pairs = [r["pair"] for r in rows]
        densities = [r["avg_density"] for r in rows]
        colors = ["green" if r["in_target"] else "tomato" for r in rows]

        plt.figure(figsize=(10, 5))
        bars = plt.bar(pairs, densities, color=colors)
        plt.axhline(2, color="blue", linestyle="--", label="Target min (2%)")
        plt.axhline(30, color="purple", linestyle="--", label="Target max (30%)")
        plt.xlabel("Canny (low, high)")
        plt.ylabel("Avg Edge Density (%)")
        plt.title("Canny Threshold Pairs vs Average Edge Density")
        plt.legend()
        plt.xticks(rotation=30)
        plt.tight_layout()
        save_fig("sweep4_canny_thresholds.png")

    write_csv(rows, ["low", "high", "pair", "avg_density", "in_target"],
              "sweep4_canny.csv")
    return rows


# SWEEP 5 — HOG Detection Scale (Violence / Proximity Module)


def sweep_hog_scale(test_imgs: list, scales=None, sample: int = 30):
    """Sweep HOG people-detector scale parameters."""
    print_header("SWEEP 5 — HOG Detection Scale (Violence Module)")

    if scales is None:
        scales = [1.02, 1.03, 1.05, 1.07, 1.10, 1.15]

    # Initialize HOG with proper error handling
    try:
        hog = cv2.HOGDescriptor()
        # Try the correct method name
        try:
            hog.setSVMDetector(cv2.HOGDescriptor_getDefaultPeopleDetector())
        except AttributeError:
            # Fallback for some OpenCV versions
            hog.setSVMDetector(cv2.HOGDescriptor().getDefaultPeopleDetector())
        HOG_AVAILABLE = True
    except Exception as e:
        print(f"[WARN] HOG not available: {e}")
        HOG_AVAILABLE = False
        return []

    imgs_s = test_imgs[:min(sample, len(test_imgs))]
    rows = []

    for scale in scales:
        times, total_detections, total = [], 0, 0

        for img_path in imgs_s:
            img = cv2.imread(img_path)
            if img is None:
                continue
            total += 1

            t0 = time.time()
            try:
                boxes, weights = hog.detectMultiScale(
                    img,
                    winStride=(8, 8),
                    padding=(8, 8),
                    scale=scale,
                )
                n = sum(1 for wt in weights if wt > 0.1) if len(weights) > 0 else 0
            except Exception:
                n = 0
            times.append(time.time() - t0)
            total_detections += n

        avg_ms = float(np.mean(times)) * 1000 if times else 0.0
        fps = 1000.0 / avg_ms if avg_ms > 0 else 0.0
        avg_detections = total_detections / total if total > 0 else 0.0

        row = {
            "hog_scale": scale,
            "avg_ms": round(avg_ms, 2),
            "fps": round(fps, 2),
            "avg_detections": round(avg_detections, 3),
        }
        rows.append(row)
        print(f"   scale={scale:.2f}  avg={avg_ms:.1f}ms  "
              f"FPS={fps:.1f}  avg_detections={avg_detections:.2f}")

    if rows:
        viable = [r for r in rows if r["fps"] >= 5]
        if viable:
            best = max(viable, key=lambda r: r["avg_detections"])
            print(f"\n   ★ Recommended scale : {best['hog_scale']}  "
                  f"(FPS={best['fps']:.1f}, avg_detections={best['avg_detections']:.2f})")

        fig, ax1 = plt.subplots(figsize=(9, 5))
        ax2 = ax1.twinx()
        x = [r["hog_scale"] for r in rows]
        ax1.plot(x, [r["fps"] for r in rows], "o-", color="steelblue", label="FPS")
        ax2.plot(x, [r["avg_detections"] for r in rows], "s--", color="tomato",
                 label="Avg Detections per Frame")
        ax1.set_xlabel("HOG Scale")
        ax1.set_ylabel("FPS", color="steelblue")
        ax2.set_ylabel("Avg Detections / Frame", color="tomato")
        ax1.set_title("HOG Scale vs Processing Speed & Detection Count")
        lines1, labels1 = ax1.get_legend_handles_labels()
        lines2, labels2 = ax2.get_legend_handles_labels()
        ax1.legend(lines1 + lines2, labels1 + labels2)
        plt.tight_layout()
        save_fig("sweep5_hog_scale.png")

    write_csv(rows, ["hog_scale", "avg_ms", "fps", "avg_detections"],
              "sweep5_hog_scale.csv")
    return rows


# FINAL SUMMARY


def print_summary(sweep_results: dict, total_time: float):
    """Print a consolidated recommendations table."""
    line = "═" * 65
    print(f"\n{line}")
    print("  FINE-TUNING SUMMARY — Recommended Hyperparameters")
    print(line)

    # Sweep 1 — threshold
    rows1 = sweep_results.get("threshold", [])
    if rows1:
        best = max(rows1, key=lambda r: r["f1"])
        print(f"   Recognition Threshold : {best['threshold']}"
              f"  (F1={best['f1']*100:.1f}%)")

    # Sweep 2 — resize scale
    rows2 = sweep_results.get("resize", [])
    if rows2:
        viable = [r for r in rows2 if r["fps"] >= 10]
        if viable:
            best = max(viable, key=lambda r: r["detection_rate"])
            print(f"   Resize Scale          : {best['scale']}"
                  f"  (FPS={best['fps']:.1f}, det={best['detection_rate']:.1f}%)")

    # Sweep 3 — CLAHE
    rows3 = sweep_results.get("clahe", [])
    if rows3:
        best = max(rows3, key=lambda r: r["detection_rate"])
        print(f"   CLAHE Clip Limit      : {best['clip_limit']}"
              f"  (det={best['detection_rate']:.1f}%, PSNR={best['avg_psnr_db']} dB)")

    # Sweep 4 — Canny
    rows4 = sweep_results.get("canny", [])
    if rows4:
        target = [r for r in rows4 if r["in_target"]]
        if target:
            best = min(target, key=lambda r: abs(r["avg_density"] - 10))
            print(f"   Canny Thresholds      : ({best['low']}, {best['high']})"
                  f"  (density={best['avg_density']:.1f}%)")

    # Sweep 5 — HOG scale
    rows5 = sweep_results.get("hog", [])
    if rows5:
        viable = [r for r in rows5 if r["fps"] >= 5]
        if viable:
            best = max(viable, key=lambda r: r["avg_detections"])
            print(f"   HOG Scale             : {best['hog_scale']}"
                  f"  (FPS={best['fps']:.1f}, det/frame={best['avg_detections']:.2f})")

    print()
    print(f"   Total fine-tuning time : {total_time:.2f} seconds")
    print(f"   All results saved to   : ./{OUTPUT_DIR}/")
    print(line)

    # Write combined CSV
    all_rows = []
    for sweep_name, rows in sweep_results.items():
        for row in rows:
            all_rows.append({"sweep": sweep_name, **row})

    if all_rows:
        all_keys = list(dict.fromkeys(
            ["sweep"] + [k for row in all_rows for k in row.keys()]
        ))
        write_csv(all_rows, all_keys, "finetune_summary.csv")



# MAIN


def main():
    parser = argparse.ArgumentParser(
        description="Fine-tuning sweep for CSCI435 Smart Surveillance System"
    )
    parser.add_argument("--dataset_dir", type=str, default=None)
    parser.add_argument("--skip_download", action="store_true")
    parser.add_argument(
        "--quick", action="store_true",
        help="Run with smaller sample sizes for a fast sanity-check."
    )
    args = parser.parse_args()

    SAMPLE = 20 if args.quick else 60
    LITE_SAMPLE = 15 if args.quick else 30

    overall_start = time.time()

    #  Dataset 
    dataset_dir = download_dataset(
        skip=args.skip_download,
        dataset_dir=args.dataset_dir,
    )

    test_dir = os.path.join(dataset_dir, "test", "images")
    train_dir = os.path.join(dataset_dir, "train", "images")

    test_imgs = get_image_files(test_dir)
    train_imgs = get_image_files(train_dir)

    if not test_imgs:
        print("[ERROR] No test images found. Check your dataset path.")
        sys.exit(1)

    print(f"\n[INFO] Loaded {len(test_imgs)} test images, "
          f"{len(train_imgs)} train images.")

    #  Build known encodings from train images 
    known_encodings = []
    known_names = []

    if FR_AVAILABLE and train_imgs:
        print("[INFO] Building known encodings from first 10 train images …")
        for img_path in train_imgs[:10]:
            img = cv2.imread(img_path)
            if img is None:
                continue
            rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            encs = fr.face_encodings(rgb)
            if encs:
                known_encodings.append(encs[0])
                known_names.append(Path(img_path).stem)
        print(f"[INFO] {len(known_encodings)} encodings ready.")
    else:
        print("[INFO] No face_recognition available. Some sweeps will be skipped.")

    #  Run sweeps
    sweep_results = {}

    sweep_results["threshold"] = sweep_threshold(
        test_imgs, known_encodings, known_names, sample=SAMPLE
    )
    sweep_results["resize"] = sweep_resize_scale(
        test_imgs, sample=SAMPLE
    )
    sweep_results["clahe"] = sweep_clahe(
        test_imgs, sample=SAMPLE
    )
    sweep_results["canny"] = sweep_canny(
        test_imgs, sample=LITE_SAMPLE
    )
    sweep_results["hog"] = sweep_hog_scale(
        test_imgs, sample=LITE_SAMPLE
    )

    total_time = time.time() - overall_start
    print_summary(sweep_results, total_time)


if __name__ == "__main__":
    main()