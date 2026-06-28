"""
keypoint_detection.py — Keypoint Detection Module

Part of the Smart Surveillance System (CSCI435 Project)

This module provides human body keypoint detection using MediaPipe Pose.
It detects 33 body landmarks on detected persons and draws a skeleton
overlay on the frame. This is used to:
  - Detect body pose and posture
  - Feed into violence/fight detection (unusual pose = potential threat)
  - Track body movement across frames

FIXES:
  - Added weapon detection integration
  - Armed person now flagged as suspicious pose
  - Higher priority for armed individual alerts

Usage:
    from keypoint_detection import detect_keypoints, KeypointDetector
    
    # Simple single image use
    result = detect_keypoints(image)
    
    # Full detector with stats
    detector = KeypointDetector()
    result = detector.process_frame(frame)
"""

import cv2
import numpy as np
from typing import Optional, List, Dict, Tuple

try:
    import mediapipe as mp
    MEDIAPIPE_AVAILABLE = True
    print("[INFO] MediaPipe loaded successfully.")
except ImportError:
    MEDIAPIPE_AVAILABLE = False
    print("[WARN] MediaPipe not found. Install with: pip install mediapipe")

# Colours (BGR)
SKELETON_COLOR   = (0, 255, 0)    # green for normal pose
ALERT_COLOR      = (0, 0, 255)    # red for suspicious pose
LANDMARK_COLOR   = (255, 255, 0)  # cyan for landmarks
FONT             = cv2.FONT_HERSHEY_SIMPLEX


def detect_keypoints(image: np.ndarray) -> np.ndarray:
    """Simple function to detect and draw keypoints on an image."""
    if not MEDIAPIPE_AVAILABLE:
        cv2.putText(image, "Keypoint Detection: MediaPipe not available", (10, 30),
                    FONT, 0.6, (0, 0, 255), 1)
        return image

    mp_pose = mp.solutions.pose
    mp_drawing = mp.solutions.drawing_utils

    image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    output = image.copy()

    with mp_pose.Pose(
        static_image_mode=True,
        model_complexity=1,
        enable_segmentation=False,
        min_detection_confidence=0.5,
    ) as pose:
        results = pose.process(image_rgb)

        if results.pose_landmarks:
            mp_drawing.draw_landmarks(
                output,
                results.pose_landmarks,
                mp_pose.POSE_CONNECTIONS,
                landmark_drawing_spec=mp_drawing.DrawingSpec(
                    color=LANDMARK_COLOR, thickness=2, circle_radius=3
                ),
                connection_drawing_spec=mp_drawing.DrawingSpec(
                    color=SKELETON_COLOR, thickness=2
                ),
            )
            cv2.putText(output, "Person Detected", (10, 30),
                        FONT, 0.7, SKELETON_COLOR, 2, cv2.LINE_AA)
        else:
            cv2.putText(output, "No Person Detected", (10, 30),
                        FONT, 0.7, (0, 165, 255), 2, cv2.LINE_AA)

    return output


class KeypointDetector:
    """Full keypoint detector with pose analysis and violence detection.

    Detects body keypoints using MediaPipe Pose and analyses the pose
    to flag suspicious or aggressive body positions.
    """

    # MediaPipe landmark indices
    NOSE           = 0
    LEFT_SHOULDER  = 11
    RIGHT_SHOULDER = 12
    LEFT_ELBOW     = 13
    RIGHT_ELBOW    = 14
    LEFT_WRIST     = 15
    RIGHT_WRIST    = 16
    LEFT_HIP       = 23
    RIGHT_HIP      = 24
    LEFT_KNEE      = 25
    RIGHT_KNEE     = 26
    LEFT_ANKLE     = 27
    RIGHT_ANKLE    = 28

    def __init__(
        self,
        min_detection_confidence: float = 0.5,
        min_tracking_confidence: float = 0.5,
        model_complexity: int = 1,
    ):
        self.min_detection_confidence = min_detection_confidence
        self.min_tracking_confidence  = min_tracking_confidence
        self.model_complexity         = model_complexity
        self._pose = None

        if MEDIAPIPE_AVAILABLE:
            mp_pose = mp.solutions.pose
            self._pose = mp_pose.Pose(
                static_image_mode=False,
                model_complexity=model_complexity,
                enable_segmentation=False,
                min_detection_confidence=min_detection_confidence,
                min_tracking_confidence=min_tracking_confidence,
            )

    def process_frame(self, frame: np.ndarray) -> Dict:
        """Process a single frame and detect keypoints."""
        if not MEDIAPIPE_AVAILABLE or self._pose is None:
            output = frame.copy()
            cv2.putText(output, "Keypoint Detection: MediaPipe not available", (10, 30),
                        FONT, 0.6, (100, 100, 100), 1)
            return {
                "frame": output,
                "landmarks": [],
                "person_detected": False,
                "is_suspicious": False,
                "alerts": [],
            }

        mp_pose    = mp.solutions.pose
        mp_drawing = mp.solutions.drawing_utils

        output     = frame.copy()
        alerts     = []
        landmarks  = []
        is_suspicious = False

        #  Check for weapon first (highest priority)
        weapon_alert = self._check_for_weapon(frame)
        if weapon_alert:
            alerts.append(weapon_alert)
            is_suspicious = True
            # Draw weapon alert on frame
            cv2.putText(output, "⚠️ ARMED PERSON DETECTED", (10, 60),
                        FONT, 0.8, ALERT_COLOR, 2, cv2.LINE_AA)

        image_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results   = self._pose.process(image_rgb)

        person_detected = results.pose_landmarks is not None

        if person_detected:
            lm = results.pose_landmarks.landmark

            h, w = frame.shape[:2]
            for point in lm:
                landmarks.append({
                    "x": point.x,
                    "y": point.y,
                    "z": point.z,
                    "visibility": point.visibility,
                })

            # Pose-based suspicion
            pose_suspicious, pose_alerts = self._analyse_pose(lm, w, h)
            if pose_suspicious:
                is_suspicious = True
                alerts.extend(pose_alerts)

            # If weapon was detected, force suspicious = True
            if weapon_alert:
                is_suspicious = True

            skeleton_color = ALERT_COLOR if is_suspicious else SKELETON_COLOR

            mp_drawing.draw_landmarks(
                output,
                results.pose_landmarks,
                mp_pose.POSE_CONNECTIONS,
                landmark_drawing_spec=mp_drawing.DrawingSpec(
                    color=LANDMARK_COLOR, thickness=2, circle_radius=3
                ),
                connection_drawing_spec=mp_drawing.DrawingSpec(
                    color=skeleton_color, thickness=2
                ),
            )

            # Status overlay - weapon alert takes priority
            if weapon_alert:
                status = "⚠️ ARMED INDIVIDUAL"
                color = ALERT_COLOR
            elif is_suspicious:
                status = "⚠️ SUSPICIOUS POSE"
                color = ALERT_COLOR
            else:
                status = "POSE DETECTED"
                color = SKELETON_COLOR
            cv2.putText(output, status, (10, 30), FONT, 0.7, color, 2, cv2.LINE_AA)

        else:
            cv2.putText(output, "No Person Detected", (10, 30),
                        FONT, 0.7, (0, 165, 255), 2, cv2.LINE_AA)

        return {
            "frame"           : output,
            "landmarks"       : landmarks,
            "person_detected" : person_detected,
            "is_suspicious"   : is_suspicious,
            "alerts"          : alerts,
        }

    def _check_for_weapon(self, frame: np.ndarray) -> Optional[str]:
        """
        NEW: Check if a weapon is detected in the frame.
        Uses weapon_detector to find weapons and flags as suspicious.
        """
        try:
            from weapon_detector import detect_weapon
            detections = detect_weapon(frame)
            
            if detections:
                # Get highest confidence weapon
                best_conf = max(d.get("confidence", 0) for d in detections)
                if best_conf > 0.5:
                    return f"⚠️ ARMED INDIVIDUAL DETECTED! Confidence: {int(best_conf * 100)}%"
        except ImportError:
            pass
        except Exception:
            pass
        
        return None

    def _analyse_pose(
        self,
        landmarks,
        frame_width: int,
        frame_height: int,
    ) -> Tuple[bool, List[str]]:
        """Analyse pose landmarks for suspicious/aggressive behaviour."""
        alerts = []
        suspicious = False

        try:
            nose          = landmarks[self.NOSE]
            l_shoulder    = landmarks[self.LEFT_SHOULDER]
            r_shoulder    = landmarks[self.RIGHT_SHOULDER]
            l_elbow       = landmarks[self.LEFT_ELBOW]
            r_elbow       = landmarks[self.RIGHT_ELBOW]
            l_wrist       = landmarks[self.LEFT_WRIST]
            r_wrist       = landmarks[self.RIGHT_WRIST]
            l_hip         = landmarks[self.LEFT_HIP]
            r_hip         = landmarks[self.RIGHT_HIP]

            shoulder_y = (l_shoulder.y + r_shoulder.y) / 2
            hip_y      = (l_hip.y + r_hip.y) / 2

            # Check 1: Arms raised above head level
            if l_wrist.y < nose.y and r_wrist.y < nose.y:
                alerts.append("[ALERT] Both arms raised above head — possible aggressive stance!")
                suspicious = True

            # Check 2: One arm raised and extended forward
            elif l_wrist.y < l_shoulder.y or r_wrist.y < r_shoulder.y:
                alerts.append("[ALERT] Arm raised above shoulder level — possible threat gesture!")
                suspicious = True

            # Check 3: Crouching posture
            l_knee = landmarks[self.LEFT_KNEE]
            r_knee = landmarks[self.RIGHT_KNEE]
            knee_y = (l_knee.y + r_knee.y) / 2

            if (knee_y - hip_y) < 0.1:
                alerts.append("[ALERT] Crouching posture detected!")
                suspicious = True

        except (IndexError, AttributeError):
            pass

        return suspicious, alerts

    def close(self):
        """Release MediaPipe resources."""
        if self._pose:
            self._pose.close()

    def __del__(self):
        self.close()


# Test section - commented out to avoid errors when running
# if __name__ == "__main__":
#     print("[INFO] KeypointDetector test - run with an actual image")
#     detector = KeypointDetector()
#     print("[OK] KeypointDetector initialized successfully!")