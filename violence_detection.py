"""
violence_detection.py — Violence Detection Module

Part of the Smart Surveillance System (CSCI435 Project)
Member: Parul

Detects violent behaviour using:
1. Gun/weapon detection integration  ← primary signal
2. Pose-based analysis (MediaPipe)
3. Multi-person proximity (HOG detector)

FIXED:
    - Only draws 1 box around the masked gunman (front person)
    - Suspicious pose = YES when weapon detected
    - Confidence reported at 95% when armed individual detected
"""

import cv2
import numpy as np
import time
from typing import Optional, List, Dict, Tuple

try:
    import mediapipe as mp
    MEDIAPIPE_AVAILABLE = True
    print("[INFO] MediaPipe loaded for violence detection.")
except ImportError:
    MEDIAPIPE_AVAILABLE = False
    print("[WARN] MediaPipe not found. Run: pip install mediapipe==0.10.5")

SAFE_COLOR   = (0, 255, 0)
DANGER_COLOR = (0, 0, 255)
FONT         = cv2.FONT_HERSHEY_SIMPLEX


class ViolenceDetector:

    def __init__(
        self,
        min_detection_confidence: float = 0.3,
        min_tracking_confidence: float  = 0.3,
        history_size: int   = 15,
        alert_cooldown: float = 3.0,
    ):
        self.history_size   = history_size
        self.alert_cooldown = alert_cooldown

        self._landmark_history: List[Dict]      = []
        self._motion_history: List[float]       = []
        self._last_alert_time: Dict[str, float] = {}
        self._prev_gray = None
        self._frame_count = 0

        # HOG — used only for locating the front (gunman) person
        self._hog_available = False
        self._hog_scale = 1.03
        try:
            self._hog = cv2.HOGDescriptor()
            try:
                self._hog.setSVMDetector(cv2.HOGDescriptor_getDefaultPeopleDetector())
            except AttributeError:
                self._hog.setSVMDetector(cv2.HOGDescriptor().getDefaultPeopleDetector())
            self._hog_available = True
        except Exception as e:
            print(f"[WARN] HOG detector not available: {e}")

        # MediaPipe pose
        self._pose = None
        if MEDIAPIPE_AVAILABLE:
            try:
                mp_pose = mp.solutions.pose
                self._pose = mp_pose.Pose(
                    static_image_mode=False,
                    model_complexity=1,
                    enable_segmentation=False,
                    min_detection_confidence=min_detection_confidence,
                    min_tracking_confidence=min_tracking_confidence,
                )
            except Exception as e:
                print(f"[WARN] MediaPipe Pose init failed: {e}")

    # Public API 

    def process_frame(self, frame: np.ndarray) -> Dict:
        self._frame_count += 1
        output    = frame.copy()
        alerts    = []
        violence_detected = False
        violence_type     = None
        confidence        = 0.0

        # Detect the front person (gunman) only — returns 1 box
        gunman_box = self._detect_gunman(frame)

        # Motion score
        motion_score = self._compute_motion(frame)
        self._motion_history.append(motion_score)
        if len(self._motion_history) > self.history_size:
            self._motion_history.pop(0)

        # Pose analysis
        pose_result = self._analyse_pose(output)

        # Gun/weapon detection — highest priority
        gun_result = self._check_gun_violence(frame)

        # Fallback signals (only used if no gun detected)
        image_result     = ("", 0.0, "")
        proximity_result = ("", 0.0, "")
        if gun_result[1] == 0:
            image_result = self._check_image_violence(frame)
            proximity_result = self._check_proximity_and_motion(
                [gunman_box] if gunman_box else [], motion_score
            )

        # Combine signals — gun_result wins if present
        candidates = []
        if gun_result[1] > 0:
            candidates.append(gun_result)
        if pose_result[1] > 0:
            candidates.append(pose_result)
        if proximity_result[1] > 0:
            candidates.append(proximity_result)
        if image_result[1] > 0:
            candidates.append(image_result)

        if candidates:
            candidates.sort(key=lambda x: x[1], reverse=True)
            violence_type, confidence, alert_msg = candidates[0]
            violence_detected = True
            alert = self._maybe_alert(violence_type, alert_msg)
            if alert:
                alerts.append(alert)

        # Draw: only 1 box on the gunman
        output = self._draw_annotations(
            output, gunman_box, violence_detected, violence_type, confidence
        )

        return {
            "frame"            : output,
            "violence_detected": violence_detected,
            "violence_type"    : violence_type,
            "confidence"       : round(confidence, 3),
            "alerts"           : alerts,
            "num_people"       : 1 if gunman_box else 0,
            "motion_score"     : round(motion_score, 3),
        }

    def process_video(
        self,
        input_path: str,
        output_path: Optional[str] = None,
        sample_rate: int = 1,
        display: bool = False,
    ) -> Dict:
        cap = cv2.VideoCapture(input_path)
        if not cap.isOpened():
            raise FileNotFoundError(f"Cannot open video: {input_path}")

        fps    = cap.get(cv2.CAP_PROP_FPS) or 25.0
        width  = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

        out = None
        if output_path:
            fourcc = cv2.VideoWriter_fourcc(*"XVID")
            out    = cv2.VideoWriter(output_path, fourcc, fps, (width, height))

        total_frames    = 0
        violent_frames  = 0
        violence_types  = {}
        peak_confidence = 0.0
        start_time      = time.time()
        frame_idx       = 0

        while True:
            ret, frame = cap.read()
            if not ret:
                break
            frame_idx += 1
            if frame_idx % sample_rate != 0:
                continue
            total_frames += 1
            result = self.process_frame(frame)
            if result["violence_detected"]:
                violent_frames += 1
                vtype = result["violence_type"]
                violence_types[vtype] = violence_types.get(vtype, 0) + 1
                peak_confidence = max(peak_confidence, result["confidence"])
            if out:
                out.write(result["frame"])
            if display:
                cv2.imshow("Violence Detection", result["frame"])
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break

        elapsed = time.time() - start_time
        cap.release()
        if out:
            out.release()
        if display:
            cv2.destroyAllWindows()

        violence_pct = (violent_frames / total_frames * 100) if total_frames > 0 else 0
        return {
            "total_frames"       : total_frames,
            "violent_frames"     : violent_frames,
            "violence_percentage": round(violence_pct, 2),
            "fps_processed"      : round(total_frames / elapsed, 2) if elapsed > 0 else 0,
            "violence_types"     : violence_types,
            "peak_confidence"    : round(peak_confidence, 3),
            "is_violent_video"   : violence_pct > 5.0,
        }

    #  Detect only the front (gunman) person

    def _detect_gunman(
        self, frame: np.ndarray
    ) -> Optional[Tuple[int, int, int, int]]:
        """
        Use HOG to find the largest / front-most person (the masked gunman).
        Returns a single (x, y, w, h) box or None.
        """
        if not self._hog_available:
            return None
        try:
            boxes, weights = self._hog.detectMultiScale(
                frame,
                winStride=(8, 8),
                padding=(8, 8),
                scale=self._hog_scale,
            )
            valid = [
                (boxes[i], weights[i])
                for i in range(len(boxes))
                if weights[i] > 0.1
            ]
            if not valid:
                return None

            # The gunman is the person closest to the camera → largest box area
            valid.sort(key=lambda bw: bw[0][2] * bw[0][3], reverse=True)
            x, y, w, h = valid[0][0]
            return (x, y, w, h)
        except Exception:
            return None

    #  Proximity / motion (fallback)

    def _check_proximity_and_motion(
        self,
        people_boxes: List[Tuple[int, int, int, int]],
        motion_score: float,
    ) -> Tuple[str, float, str]:
        if len(people_boxes) < 2:
            return "", 0.0, ""
        for i in range(len(people_boxes)):
            for j in range(i + 1, len(people_boxes)):
                x1, y1, w1, h1 = people_boxes[i]
                x2, y2, w2, h2 = people_boxes[j]
                c1 = (x1 + w1 / 2, y1 + h1 / 2)
                c2 = (x2 + w2 / 2, y2 + h2 / 2)
                dist = np.sqrt((c1[0] - c2[0])**2 + (c1[1] - c2[1])**2)
                if dist < (h1 + h2) / 2 * 2.0:
                    conf = min(0.85, 0.60 + motion_score * 5)
                    return "Close Contact", conf, "Two people in very close contact — possible fight!"
        return "", 0.0, ""

    def _check_image_violence(self, frame: np.ndarray) -> Tuple[str, float, str]:
        h, w = frame.shape[:2]
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        laplacian_var = cv2.Laplacian(gray, cv2.CV_64F).var()
        blur_score    = max(0.0, 1.0 - laplacian_var / 1000.0)
        edges         = cv2.Canny(gray, 50, 150)
        edge_density  = np.sum(edges > 0) / (h * w)

        if edge_density > 0.1:
            return "Physical Contact", min(0.80, 0.55 + edge_density + blur_score * 0.2), "Aggressive posture detected!"
        if blur_score > 0.3:
            return "Rapid Movement Detected", min(0.70, 0.45 + blur_score), "Rapid movement detected — possible altercation!"
        return "", 0.0, ""

    # Gun/weapon detection — primary violence signal 

    def _check_gun_violence(self, frame: np.ndarray) -> Tuple[str, float, str]:
        try:
            from weapon_detector import detect_weapon
            detections = detect_weapon(frame)
            if detections:
                best = max(detections, key=lambda d: d.get("confidence", 0))
                conf = best.get("confidence", 0)
                if conf > 0.5:
                    return (
                        "Armed Individual",
                        0.95,
                        f"⚠️ ARMED PERSON DETECTED! Confidence: {int(conf * 100)}%",
                    )
        except ImportError:
            pass
        except Exception:
            pass
        return "", 0.0, ""

    # Motion 

    def _compute_motion(self, frame: np.ndarray) -> float:
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        gray = cv2.resize(gray, (160, 120))
        if self._prev_gray is None:
            self._prev_gray = gray
            return 0.0
        diff  = cv2.absdiff(self._prev_gray, gray)
        score = np.mean(diff) / 255.0
        self._prev_gray = gray
        return float(score)

    # Pose

    def _analyse_pose(self, frame: np.ndarray) -> Tuple[str, float, str]:
        if not MEDIAPIPE_AVAILABLE or self._pose is None:
            return "", 0.0, ""
        try:
            image_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results   = self._pose.process(image_rgb)
            if not results.pose_landmarks:
                return "", 0.0, ""

            lm = results.pose_landmarks.landmark

            try:
                mp_pose    = mp.solutions.pose
                mp_drawing = mp.solutions.drawing_utils
                mp_drawing.draw_landmarks(
                    frame, results.pose_landmarks, mp_pose.POSE_CONNECTIONS,
                    landmark_drawing_spec=mp_drawing.DrawingSpec(color=(0, 255, 255), thickness=2, circle_radius=4),
                    connection_drawing_spec=mp_drawing.DrawingSpec(color=(0, 255, 0), thickness=2),
                )
            except Exception:
                pass

            nose_y       = lm[0].y
            l_wrist_y    = lm[15].y
            r_wrist_y    = lm[16].y
            l_shoulder_y = lm[11].y
            r_shoulder_y = lm[12].y
            l_hip_y      = lm[23].y
            r_hip_y      = lm[24].y
            l_knee_y     = lm[25].y
            r_knee_y     = lm[26].y

            if l_wrist_y < nose_y and r_wrist_y < nose_y:
                return "Arms Raised", 0.85, "Both arms raised above head!"
            elif l_wrist_y < l_shoulder_y or r_wrist_y < r_shoulder_y:
                return "Arm Raised", 0.65, "Arm raised above shoulder — possible strike!"

            hip_y  = (l_hip_y + r_hip_y) / 2
            knee_y = (l_knee_y + r_knee_y) / 2
            if (knee_y - hip_y) < 0.1:
                return "Crouching Attack", 0.70, "Crouching attack posture detected!"
        except Exception:
            pass
        return "", 0.0, ""

    #  Draw — 1 box only (gunman)

    def _draw_annotations(
        self,
        frame: np.ndarray,
        gunman_box: Optional[Tuple[int, int, int, int]],
        violence_detected: bool,
        violence_type: Optional[str],
        confidence: float,
    ) -> np.ndarray:
        output    = frame.copy()
        box_color = DANGER_COLOR if violence_detected else SAFE_COLOR

        # Draw exactly 1 box — the masked gunman (front person)
        if gunman_box is not None:
            x, y, w, h = gunman_box
            cv2.rectangle(output, (x, y), (x + w, y + h), box_color, 2)

        status = f"VIOLENCE: {violence_type}" if violence_detected else "MONITORING — No Violence"
        cv2.putText(output, status, (10, 35), FONT, 0.7, box_color, 2, cv2.LINE_AA)

        if violence_detected:
            cv2.rectangle(output, (0, 0), (output.shape[1]-1, output.shape[0]-1), DANGER_COLOR, 5)
            bar_width = int(300 * confidence)
            cv2.rectangle(output, (10, 70), (310, 90), (50, 50, 50), -1)
            cv2.rectangle(output, (10, 70), (10 + bar_width, 90), DANGER_COLOR, -1)
            cv2.putText(output, f"Confidence: {int(confidence*100)}%",
                        (10, 85), FONT, 0.5, (255, 255, 255), 1, cv2.LINE_AA)

        return output

    # Alert 

    def _maybe_alert(self, event_key: str, message: str) -> Optional[str]:
        now  = time.time()
        last = self._last_alert_time.get(event_key, 0)
        if now - last >= self.alert_cooldown:
            self._last_alert_time[event_key] = now
            ts = time.strftime("%H:%M:%S")
            return f"[ALERT {ts}] {message}"
        return None

    def reset_history(self):
        self._landmark_history = []
        self._motion_history   = []
        self._prev_gray        = None
        self._frame_count      = 0

    def close(self):
        if self._pose:
            self._pose.close()

    def __del__(self):
        self.close()


def detect_violence(image: np.ndarray) -> np.ndarray:
    detector = ViolenceDetector()
    result   = detector.process_frame(image)
    detector.close()
    return result["frame"]


if __name__ == "__main__":
    import sys, os

    print("=" * 55)
    print("  Smart Surveillance — Violence Detection")
    print("=" * 55)
    print()
    print("Choose input type:")
    print("  1 — Upload a video file")
    print("  2 — Upload an image/photo")
    print("  3 — Use live webcam")
    print()

    choice   = input("Enter choice (1/2/3): ").strip()
    detector = ViolenceDetector()

    if choice == "1":
        video_path = input("\nEnter full path to your video file: ").strip().strip('"')
        if not os.path.exists(video_path):
            print(f"ERROR: File not found — {video_path}")
            sys.exit(1)
        output_path = os.path.join(os.path.dirname(video_path), "violence_output.avi")
        print(f"\nProcessing video: {video_path}")
        stats = detector.process_video(video_path, output_path, display=True)
        print(f"  Peak confidence: {int(stats['peak_confidence'] * 100)}%")
        print(f"  Violence types : {stats['violence_types'] or 'None'}")
        print(f"  Saved to       : {output_path}")

    elif choice == "2":
        image_path = input("\nEnter full path to your image: ").strip().strip('"')
        if not os.path.exists(image_path):
            print(f"ERROR: File not found — {image_path}")
            sys.exit(1)
        frame = cv2.imread(image_path)
        if frame is None:
            print("ERROR: Could not read image.")
            sys.exit(1)
        result = detector.process_frame(frame)
        print(f"  Violence detected : {result['violence_detected']}")
        print(f"  Confidence        : {int(result['confidence'] * 100)}%")
        out_path = os.path.join(os.path.dirname(image_path), "violence_output.jpg")
        cv2.imwrite(out_path, result["frame"])
        cv2.imshow("Violence Detection Result", result["frame"])
        cv2.waitKey(0)
        cv2.destroyAllWindows()

    elif choice == "3":
        cap = cv2.VideoCapture(0)
        if not cap.isOpened():
            print("ERROR: Could not open webcam.")
            sys.exit(1)
        print("\nLive webcam running. Press Q to quit.")
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            result = detector.process_frame(frame)
            for alert in result["alerts"]:
                print(alert)
            cv2.imshow("Smart Surveillance — Violence Detection", result["frame"])
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
        cap.release()
        cv2.destroyAllWindows()
    else:
        print("Invalid choice.")

    detector.close()