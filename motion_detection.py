"""
motion_detection.py — Core Motion Detection & Background Subtraction Module

This module implements multiple background subtraction and motion detection
algorithms for real-time video surveillance:

  1. MOG2 Background Subtractor (Mixture of Gaussians)
  2. KNN Background Subtractor (K-Nearest Neighbours)
  3. Frame Differencing (consecutive frame comparison)
  4. Adaptive Motion Detector (combines methods with contour analysis)

All detectors support:
  - Live webcam feeds
  - Uploaded video files (.mp4, .avi, .mov)
  - Image sequences / uploaded images (change detection between frames)

Key improvements for real-world webcam performance:
  - Proper shadow removal (shadows cause false positives on skin/cheeks)
  - Aggressive morphological cleanup to eliminate pixel-level noise
  - Contour quality filtering (solidity, aspect ratio) to reject garbage
  - Smaller blur kernel to preserve small but real motion (tongue, fingers)
  - Learning rate control for faster background adaptation
  - Webcam-optimised preset with tuned parameters

Usage:
  from motion_detection import MotionDetector

  detector = MotionDetector(method='mog2')
  mask, annotated_frame = detector.process_frame(frame)
"""

import cv2
import numpy as np
from typing import Tuple, Optional, Dict, List



# Morphological operations to clean up foreground masks


def clean_mask(
    mask: np.ndarray,
    kernel_size: int = 7,
    morph_iterations: int = 2,
    dilate_iterations: int = 2,
) -> np.ndarray:
    """Apply morphological operations to remove noise and solidify foreground.

    Processing pipeline:
      1. Opening (erosion + dilation): removes small isolated noise pixels
         that often appear on skin, clothing textures, and compression
         artifacts in webcam feeds.
      2. Closing (dilation + erosion): fills small holes inside genuine
         foreground regions so they form cohesive blobs.
      3. Dilation: expands the foreground regions slightly to merge nearby
         fragments and ensure bounding boxes capture the full extent of
         moving objects.

    Args:
        mask: Binary foreground mask (uint8, 0 or 255).
        kernel_size: Size of the elliptical morphological kernel. Default 7
                     (larger than typical to handle webcam noise).
        morph_iterations: Iterations for open/close operations. Default 2.
        dilate_iterations: Extra dilation passes after closing. Default 2.

    Returns:
        Cleaned binary mask (uint8, 0 or 255).
    """
    kernel = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE, (kernel_size, kernel_size)
    )
    # Step 1: Opening — removes small noise spots (like cheek texture noise)
    cleaned = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=morph_iterations)
    # Step 2: Closing — fills small holes inside genuine motion regions
    cleaned = cv2.morphologyEx(cleaned, cv2.MORPH_CLOSE, kernel, iterations=morph_iterations)
    # Step 3: Extra dilation — merges nearby fragments into cohesive regions
    cleaned = cv2.dilate(cleaned, kernel, iterations=dilate_iterations)
    return cleaned



# Contour quality filtering


def is_valid_contour(
    contour: np.ndarray,
    min_area: int = 800,
    min_solidity: float = 0.3,
    min_aspect_ratio: float = 0.05,
    max_aspect_ratio: float = 20.0,
) -> bool:
    """Check whether a contour represents genuine motion, not noise.

    This function applies several geometric tests to filter out garbage
    detections that plague webcam feeds:

      - Area: Must exceed min_area to eliminate tiny pixel-level noise.
      - Solidity: Ratio of contour area to bounding rectangle area. Very
        low solidity (e.g., a single diagonal line) indicates noise rather
        than a real object. A value like 0.3 filters out thin streaks while
        accepting elongated but solid objects like arms.
      - Aspect ratio: Filters out extremely thin horizontal or vertical
        lines that are typically compression artifacts or edge noise.

    Args:
        contour: OpenCV contour array.
        min_area: Minimum contour area in pixels. Default 800.
        min_solidity: Minimum solidity (contour_area / bounding_area).
                      Default 0.3.
        min_aspect_ratio: Minimum width/height ratio. Default 0.05.
        max_aspect_ratio: Maximum width/height ratio. Default 20.0.

    Returns:
        True if the contour passes all quality checks.
    """
    area = cv2.contourArea(contour)
    if area < min_area:
        return False

    x, y, w, h = cv2.boundingRect(contour)
    if h == 0 or w == 0:
        return False

    # Solidity check: eliminates thin lines and scattered pixel clusters
    bounding_area = w * h
    solidity = area / bounding_area
    if solidity < min_solidity:
        return False

    # Aspect ratio check: eliminates extremely thin streaks
    aspect = w / h
    if aspect < min_aspect_ratio or aspect > max_aspect_ratio:
        return False

    return True



# Draw bounding boxes with quality filtering


def draw_motion_boxes(
    frame: np.ndarray,
    mask: np.ndarray,
    min_area: int = 800,
    min_solidity: float = 0.3,
    color: Tuple[int, int, int] = (0, 255, 0),
    thickness: int = 2,
    merge_overlap: float = 0.3,
) -> np.ndarray:
    """Draw bounding boxes around validated motion regions on the frame.

    Unlike a simple area filter, this function applies multiple quality
    checks (solidity, aspect ratio) to ensure only genuine motion regions
    get bounding boxes. Nearby overlapping boxes are merged to avoid
    multiple boxes on a single moving object.

    Args:
        frame: Original BGR frame to annotate.
        mask: Binary foreground mask (uint8, 0 or 255).
        min_area: Minimum contour area (pixels). Default 800.
        min_solidity: Minimum solidity for contour validation. Default 0.3.
        color: BGR colour for bounding box. Default green (0,255,0).
        thickness: Line thickness. Default 2.
        merge_overlap: IoU threshold for merging nearby boxes. Default 0.3.

    Returns:
        Annotated frame with bounding boxes and labels drawn.
    """
    annotated = frame.copy()
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    # Collect valid bounding boxes
    boxes = []
    for contour in contours:
        if is_valid_contour(contour, min_area=min_area, min_solidity=min_solidity):
            x, y, w, h = cv2.boundingRect(contour)
            boxes.append((x, y, w, h))

    # Merge overlapping boxes (multiple contours on same object)
    boxes = _merge_boxes(boxes, overlap_threshold=merge_overlap)

    # Draw the final boxes
    for i, (x, y, w, h) in enumerate(boxes):
        cv2.rectangle(annotated, (x, y), (x + w, y + h), color, thickness)
        # Compute area for the label
        cv2.putText(
            annotated,
            f"Motion #{i + 1} ({w * h}px)",
            (x, y - 10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            color,
            thickness,
        )

    return annotated


def _merge_boxes(
    boxes: List[Tuple[int, int, int, int]],
    overlap_threshold: float = 0.3,
) -> List[Tuple[int, int, int, int]]:
    """Merge overlapping bounding boxes using IoU-based greedy matching.

    When multiple contours belong to the same moving object, this function
    merges them into a single bounding box so we don't get 3-4 boxes on
    one person.

    Args:
        boxes: List of (x, y, w, h) bounding boxes.
        overlap_threshold: IoU threshold for merging. Default 0.3.

    Returns:
        List of merged (x, y, w, h) bounding boxes.
    """
    if not boxes:
        return []

    merged = list(boxes)
    changed = True

    while changed:
        changed = False
        new_merged = []
        used = [False] * len(merged)

        for i in range(len(merged)):
            if used[i]:
                continue
            current = merged[i]
            for j in range(i + 1, len(merged)):
                if used[j]:
                    continue
                if _iou(current, merged[j]) > overlap_threshold:
                    # Merge: take the enclosing rectangle
                    x1 = min(current[0], merged[j][0])
                    y1 = min(current[1], merged[j][1])
                    x2 = max(current[0] + current[2], merged[j][0] + merged[j][2])
                    y2 = max(current[1] + current[3], merged[j][1] + merged[j][3])
                    current = (x1, y1, x2 - x1, y2 - y1)
                    used[j] = True
                    changed = True
            new_merged.append(current)

        merged = new_merged

    return merged


def _iou(box1: Tuple[int, int, int, int], box2: Tuple[int, int, int, int]) -> float:
    """Compute Intersection over Union between two bounding boxes.

    Args:
        box1, box2: (x, y, w, h) tuples.

    Returns:
        IoU value between 0.0 and 1.0.
    """
    x1 = max(box1[0], box2[0])
    y1 = max(box1[1], box2[1])
    x2 = min(box1[0] + box1[2], box2[0] + box2[2])
    y2 = min(box1[1] + box1[3], box2[1] + box2[3])

    intersection = max(0, x2 - x1) * max(0, y2 - y1)
    area1 = box1[2] * box1[3]
    area2 = box2[2] * box2[3]
    union = area1 + area2 - intersection

    return intersection / union if union > 0 else 0.0



# MotionDetector class


class MotionDetector:
    """Unified motion detection interface supporting multiple algorithms.

    This class provides a single, consistent interface for background
    subtraction and motion detection using several well-known algorithms.
    It maintains internal state (previous frame, background model) across
    calls to process_frame(), making it suitable for real-time video streams.

    Supported methods:
      - 'mog2': Gaussian Mixture Model (GMM) background subtraction.
                Robust to lighting changes and multimodal backgrounds.
      - 'knn':  K-Nearest Neighbours background subtraction.
                Good for scenes with frequent background changes.
      - 'frame_diff': Simple consecutive frame differencing.
                      Fastest method, works well in controlled environments.
      - 'adaptive': Combines MOG2 with frame differencing for robust
                    detection in both slow and fast motion scenarios.

    Webcam-optimised defaults:
      The default parameters are tuned for webcam feeds (indoor surveillance)
      with aggressive noise filtering, shadow removal, and a higher min_area
      to prevent the false positives you see on skin textures and compression
      artifacts.

    Example:
        >>> cap = cv2.VideoCapture(0)
        >>> detector = MotionDetector(method='mog2')
        >>> while True:
        ...     ret, frame = cap.read()
        ...     if not ret: break
        ...     mask, annotated = detector.process_frame(frame)
        ...     cv2.imshow('Motion', annotated)
        ...     if cv2.waitKey(1) & 0xFF == ord('q'): break
    """

    # Webcam-optimised defaults (tuned for real face/webcam scenarios)
    DEFAULT_MOG2_HISTORY = 300
    DEFAULT_MOG2_VAR_THRESHOLD = 25       # Higher = less sensitive to tiny changes
    DEFAULT_MOG2_DETECT_SHADOWS = True
    DEFAULT_KNN_HISTORY = 300
    DEFAULT_KNN_DIST2_THRESHOLD = 600.0   # Higher = less sensitive
    DEFAULT_KNN_DETECT_SHADOWS = True
    DEFAULT_MIN_AREA = 800                # Higher to filter out cheek/noise boxes
    DEFAULT_MIN_SOLIDITY = 0.3            # Reject thin streaks
    DEFAULT_KERNEL_SIZE = 7               # Larger kernel for more aggressive cleanup
    DEFAULT_MORPH_ITERATIONS = 2
    DEFAULT_DILATE_ITERATIONS = 2         # Extra dilation to merge fragments
    DEFAULT_FRAME_DIFF_THRESHOLD = 30     # Slightly higher to ignore subtle noise
    DEFAULT_BLUR_KERNEL = 11              # Smaller than 21 to preserve small motion
    DEFAULT_LEARNING_RATE = -1            # Auto learning rate (OpenCV default)

    def __init__(
        self,
        method: str = 'mog2',
        mog2_history: int = DEFAULT_MOG2_HISTORY,
        mog2_var_threshold: int = DEFAULT_MOG2_VAR_THRESHOLD,
        mog2_detect_shadows: bool = DEFAULT_MOG2_DETECT_SHADOWS,
        knn_history: int = DEFAULT_KNN_HISTORY,
        knn_dist2_threshold: float = DEFAULT_KNN_DIST2_THRESHOLD,
        knn_detect_shadows: bool = DEFAULT_KNN_DETECT_SHADOWS,
        min_area: int = DEFAULT_MIN_AREA,
        min_solidity: float = DEFAULT_MIN_SOLIDITY,
        kernel_size: int = DEFAULT_KERNEL_SIZE,
        morph_iterations: int = DEFAULT_MORPH_ITERATIONS,
        dilate_iterations: int = DEFAULT_DILATE_ITERATIONS,
        frame_diff_threshold: int = DEFAULT_FRAME_DIFF_THRESHOLD,
        blur_kernel: int = DEFAULT_BLUR_KERNEL,
        learning_rate: float = DEFAULT_LEARNING_RATE,
    ):
        """Initialise the MotionDetector with the chosen algorithm.

        Args:
            method: Detection algorithm — one of 'mog2', 'knn', 'frame_diff', 'adaptive'.
            mog2_history: Number of frames used to build the MOG2 background model.
                          Lower values adapt faster to background changes.
            mog2_var_threshold: Threshold on the squared Mahalanobis distance for MOG2.
                                Higher values = less sensitive = fewer false positives.
            mog2_detect_shadows: Whether MOG2 should detect shadows (marked as 127).
            knn_history: Number of frames for KNN background model.
            knn_dist2_threshold: Threshold on squared distance for KNN.
                                 Higher = less sensitive.
            knn_detect_shadows: Whether KNN should detect shadows.
            min_area: Minimum contour area to be considered valid motion (pixels).
                      800+ eliminates tiny cheek/noise boxes.
            min_solidity: Minimum solidity (0-1) for contour quality filtering.
            kernel_size: Size of the morphological kernel for mask cleanup.
            morph_iterations: Number of morphological open/close iterations.
            dilate_iterations: Extra dilation passes after morphological cleanup.
            frame_diff_threshold: Pixel intensity difference threshold for differencing.
                                  Higher = less sensitive to subtle changes.
            blur_kernel: Gaussian blur kernel size (must be odd). Smaller preserves
                         fine motion; larger removes more noise.
            learning_rate: Background model learning rate (-1 = auto, 0 = frozen,
                           higher = adapts faster. 0.005-0.01 is good for webcams).
        """
        self.method = method.lower()
        self.min_area = min_area
        self.min_solidity = min_solidity
        self.kernel_size = kernel_size
        self.morph_iterations = morph_iterations
        self.dilate_iterations = dilate_iterations
        self.frame_diff_threshold = frame_diff_threshold
        self.blur_kernel = blur_kernel
        self.learning_rate = learning_rate

        # Store params for reset
        self._mog2_history = mog2_history
        self._mog2_var_threshold = mog2_var_threshold
        self._mog2_detect_shadows = mog2_detect_shadows
        self._knn_history = knn_history
        self._knn_dist2_threshold = knn_dist2_threshold
        self._knn_detect_shadows = knn_detect_shadows

        # Initialise the chosen background subtractor 
        if self.method == 'mog2':
            self.bg_subtractor = cv2.createBackgroundSubtractorMOG2(
                history=mog2_history,
                varThreshold=mog2_var_threshold,
                detectShadows=mog2_detect_shadows,
            )
        elif self.method == 'knn':
            self.bg_subtractor = cv2.createBackgroundSubtractorKNN(
                history=knn_history,
                dist2Threshold=knn_dist2_threshold,
                detectShadows=knn_detect_shadows,
            )
        elif self.method == 'frame_diff':
            self.bg_subtractor = None
        elif self.method == 'adaptive':
            self.bg_subtractor = cv2.createBackgroundSubtractorMOG2(
                history=mog2_history,
                varThreshold=mog2_var_threshold,
                detectShadows=mog2_detect_shadows,
            )
        else:
            raise ValueError(
                f"Unknown method '{method}'. Choose from: mog2, knn, frame_diff, adaptive"
            )

        self.prev_frame: Optional[np.ndarray] = None

  
    # Public API


    def process_frame(
        self,
        frame: np.ndarray,
        annotate: bool = True,
        return_mask: bool = True,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Process a single frame and return the foreground mask + annotated frame.

        Processing pipeline:
          1. Compute raw foreground mask using the selected algorithm.
          2. Remove shadows (value 127 → 0) since shadows are the #1 cause
             of false positives on faces/skin in webcam feeds.
          3. Apply morphological cleanup (open → close → dilate) to remove
             pixel-level noise and merge nearby fragments.
          4. Filter contours by area, solidity, and aspect ratio to reject
             garbage detections.
          5. Merge overlapping bounding boxes so one person gets one box.
          6. Draw bounding boxes with labels.

        Args:
            frame: Input BGR frame (numpy array from OpenCV).
            annotate: If True, draw bounding boxes and labels on the output frame.
            return_mask: If True, return the cleaned foreground mask alongside the frame.

        Returns:
            Tuple of (mask, annotated_frame).
        """
        mask = self._compute_mask(frame)
        cleaned_mask = clean_mask(
            mask,
            kernel_size=self.kernel_size,
            morph_iterations=self.morph_iterations,
            dilate_iterations=self.dilate_iterations,
        )

        if annotate:
            annotated = draw_motion_boxes(
                frame, cleaned_mask,
                min_area=self.min_area,
                min_solidity=self.min_solidity,
            )
        else:
            annotated = frame.copy()

        if return_mask:
            return cleaned_mask, annotated
        return None, annotated

    def process_image_pair(
        self,
        frame1: np.ndarray,
        frame2: np.ndarray,
        annotate: bool = True,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Compare two images (e.g., uploaded photos) and detect changes.

        This is useful for the "uploaded images" input modality. It treats
        the two images as consecutive frames and performs absolute difference
        to find regions that have changed.

        Args:
            frame1: First BGR image (reference / earlier frame).
            frame2: Second BGR image (current / later frame).
            annotate: If True, draw bounding boxes around changed regions.

        Returns:
            Tuple of (change_mask, annotated_frame2).
        """
        gray1 = cv2.cvtColor(frame1, cv2.COLOR_BGR2GRAY)
        gray2 = cv2.cvtColor(frame2, cv2.COLOR_BGR2GRAY)

        # Use smaller blur for image pairs to preserve detail
        blur_k = self.blur_kernel
        gray1 = cv2.GaussianBlur(gray1, (blur_k, blur_k), 0)
        gray2 = cv2.GaussianBlur(gray2, (blur_k, blur_k), 0)

        # Absolute difference
        diff = cv2.absdiff(gray1, gray2)
        _, mask = cv2.threshold(diff, self.frame_diff_threshold, 255, cv2.THRESH_BINARY)

        cleaned_mask = clean_mask(
            mask,
            kernel_size=self.kernel_size,
            morph_iterations=self.morph_iterations,
            dilate_iterations=self.dilate_iterations,
        )

        if annotate:
            annotated = draw_motion_boxes(
                frame2, cleaned_mask,
                min_area=self.min_area,
                min_solidity=self.min_solidity,
            )
        else:
            annotated = frame2.copy()

        return cleaned_mask, annotated

    def get_motion_stats(self, mask: np.ndarray) -> Dict:
        """Compute quantitative statistics from a foreground mask.

        This is useful for the report's "experiments and results" section,
        providing metrics like the percentage of the frame containing motion,
        the number of distinct motion regions, etc.

        Args:
            mask: Binary foreground mask (uint8, 0 or 255).

        Returns:
            Dictionary with keys:
              - 'motion_pixel_count': Total foreground pixels.
              - 'motion_percentage': Percentage of frame with motion.
              - 'num_motion_regions': Number of distinct motion contours (above min_area).
              - 'total_contour_area': Sum of all valid contour areas.
        """
        total_pixels = mask.shape[0] * mask.shape[1]
        motion_pixels = cv2.countNonZero(mask)
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        valid_contours = [c for c in contours
                          if is_valid_contour(c, min_area=self.min_area,
                                              min_solidity=self.min_solidity)]

        return {
            'motion_pixel_count': int(motion_pixels),
            'motion_percentage': round((motion_pixels / total_pixels) * 100, 4),
            'num_motion_regions': len(valid_contours),
            'total_contour_area': int(sum(cv2.contourArea(c) for c in valid_contours)),
        }

    def reset(self) -> None:
        """Reset the detector state (background model and previous frame).

        Call this when switching to a new video source or when you want
        to relearn the background model from scratch.
        """
        if self.method in ('mog2', 'adaptive'):
            self.bg_subtractor = cv2.createBackgroundSubtractorMOG2(
                history=self._mog2_history,
                varThreshold=self._mog2_var_threshold,
                detectShadows=self._mog2_detect_shadows,
            )
        elif self.method == 'knn':
            self.bg_subtractor = cv2.createBackgroundSubtractorKNN(
                history=self._knn_history,
                dist2Threshold=self._knn_dist2_threshold,
                detectShadows=self._knn_detect_shadows,
            )
        self.prev_frame = None

  
    # Internal methods


    def _compute_mask(self, frame: np.ndarray) -> np.ndarray:
        """Compute the raw foreground mask using the selected method.

        Args:
            frame: Input BGR frame.

        Returns:
            Binary foreground mask (uint8, 0 or 255).
        """
        if self.method == 'mog2' or self.method == 'knn':
            return self._bg_subtractor_mask(frame)

        elif self.method == 'frame_diff':
            return self._frame_diff_mask(frame)

        elif self.method == 'adaptive':
            return self._adaptive_mask(frame)

        return np.zeros(frame.shape[:2], dtype=np.uint8)

    def _bg_subtractor_mask(self, frame: np.ndarray) -> np.ndarray:
        """Apply MOG2 or KNN background subtractor with proper shadow removal.

        The key issue with webcam feeds is that shadow pixels (value 127 in
        the raw mask) get thresholded incorrectly. If you use a low threshold
        (e.g., 127), shadows are included as foreground → false positives on
        cheeks, walls, etc. If you use a high threshold (e.g., 200), you
        still get shadow-adjacent pixels leaking through.

        The correct approach:
          1. Get the raw mask from the subtractor (includes shadow pixels at 127).
          2. Explicitly threshold: only pixels >= 254 are real foreground.
             This completely eliminates shadow contamination.
          3. This is the #1 fix for the "boxes on my cheek" problem.

        Args:
            frame: Input BGR frame.

        Returns:
            Binary foreground mask (uint8, 0 or 255) with shadows removed.
        """
        fg_mask = self.bg_subtractor.apply(frame, learningRate=self.learning_rate)

        # Critical: Shadow pixels are 127 in the raw mask.
        # Only accept definitive foreground pixels (254-255).
        # This completely eliminates shadow-based false positives.
        _, mask = cv2.threshold(fg_mask, 254, 255, cv2.THRESH_BINARY)
        return mask

    def _frame_diff_mask(self, frame: np.ndarray) -> np.ndarray:
        """Consecutive frame differencing with smaller blur for detail.

        Uses a smaller Gaussian blur kernel (default 11x11 instead of 21x21)
        to preserve fine motion like tongue movement and finger gestures while
        still reducing noise.

        Args:
            frame: Input BGR frame.

        Returns:
            Binary foreground mask (uint8, 0 or 255).
        """
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        # Smaller blur preserves fine detail (tongue, fingers)
        gray = cv2.GaussianBlur(gray, (self.blur_kernel, self.blur_kernel), 0)

        if self.prev_frame is None:
            self.prev_frame = gray
            return np.zeros(gray.shape, dtype=np.uint8)

        diff = cv2.absdiff(self.prev_frame, gray)
        _, mask = cv2.threshold(diff, self.frame_diff_threshold, 255, cv2.THRESH_BINARY)
        self.prev_frame = gray
        return mask

    def _adaptive_mask(self, frame: np.ndarray) -> np.ndarray:
        """Adaptive: combine MOG2 mask with frame differencing mask.

        This method merges the strengths of both approaches:
          - MOG2 is excellent for slow, gradual background changes but can
            be slow to adapt to sudden lighting shifts.
          - Frame differencing catches instantaneous changes between frames
            but cannot distinguish persistent motion from temporary changes.

        The combined mask uses a bitwise OR, so any pixel detected by
        either method is included in the result.

        Args:
            frame: Input BGR frame.

        Returns:
            Binary foreground mask (uint8, 0 or 255).
        """
        mog2_mask = self._bg_subtractor_mask(frame)
        diff_mask = self._frame_diff_mask(frame)

        combined = cv2.bitwise_or(mog2_mask, diff_mask)
        return combined


# Convenience: process a video file and write output


def process_video(
    input_path: str,
    output_path: str = 'output_motion.avi',
    method: str = 'mog2',
    min_area: int = 800,
    display: bool = True,
) -> Dict:
    """Process an entire video file and write the annotated output.

    This function reads a video file frame-by-frame, applies the chosen
    motion detection algorithm, and writes an annotated video with bounding
    boxes around detected motion. It also collects per-frame statistics
    for performance evaluation.

    Args:
        input_path: Path to the input video file.
        output_path: Path for the output annotated video. Default 'output_motion.avi'.
        method: Detection algorithm ('mog2', 'knn', 'frame_diff', 'adaptive').
        min_area: Minimum contour area to consider as valid motion.
        display: If True, display the video in an OpenCV window (press 'q' to quit).

    Returns:
        Dictionary with keys:
          - 'total_frames': Total number of frames processed.
          - 'avg_motion_percentage': Average motion percentage across all frames.
          - 'avg_motion_regions': Average number of motion regions per frame.
          - 'fps': Achieved frames per second during processing.
    """
    cap = cv2.VideoCapture(input_path)
    if not cap.isOpened():
        raise FileNotFoundError(f"Cannot open video: {input_path}")

    # Video writer setup
    fps = cap.get(cv2.CAP_PROP_FPS)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fourcc = cv2.VideoWriter_fourcc(*'XVID')
    out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))

    detector = MotionDetector(method=method, min_area=min_area)

    frame_count = 0
    motion_percentages = []
    motion_regions = []

    import time
    start_time = time.time()

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        mask, annotated = detector.process_frame(frame)
        stats = detector.get_motion_stats(mask)

        # Add stats overlay to annotated frame
        info_text = (
            f"Method: {method.upper()} | "
            f"Motion: {stats['motion_percentage']:.1f}% | "
            f"Regions: {stats['num_motion_regions']}"
        )
        cv2.putText(
            annotated, info_text, (10, 30),
            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2,
        )

        out.write(annotated)

        motion_percentages.append(stats['motion_percentage'])
        motion_regions.append(stats['num_motion_regions'])
        frame_count += 1

        if display:
            cv2.imshow('Motion Detection', annotated)
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

    elapsed = time.time() - start_time
    achieved_fps = frame_count / elapsed if elapsed > 0 else 0

    cap.release()
    out.release()
    if display:
        cv2.destroyAllWindows()

    return {
        'total_frames': frame_count,
        'avg_motion_percentage': round(sum(motion_percentages) / len(motion_percentages), 4) if motion_percentages else 0,
        'avg_motion_regions': round(sum(motion_regions) / len(motion_regions), 2) if motion_regions else 0,
        'fps': round(achieved_fps, 2),
    }


# Convenience: process webcam feed in real-time


def process_webcam(
    camera_index: int = 0,
    method: str = 'mog2',
    min_area: int = 800,
    learning_rate: float = -1,
) -> None:
    """Run real-time motion detection on a live webcam feed.

    This function opens the default webcam, applies the chosen motion
    detection algorithm to each frame, and displays the result in an
    OpenCV window. Press 'q' to quit.

    The webcam mode uses tuned defaults that eliminate the false positives
    (cheek boxes, wall shadows) that appear with raw MOG2/KNN on webcams.

    Args:
        camera_index: Camera device index. Default 0 (built-in webcam).
        method: Detection algorithm ('mog2', 'knn', 'frame_diff', 'adaptive').
        min_area: Minimum contour area to consider as valid motion.
        learning_rate: Background learning rate. -1 = auto. For webcams,
                       try 0.01 for faster adaptation or 0.001 for stability.
    """
    cap = cv2.VideoCapture(camera_index)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open camera {camera_index}")

    detector = MotionDetector(method=method, min_area=min_area, learning_rate=learning_rate)

    print(f"Starting webcam motion detection ({method.upper()}). Press 'q' to quit.")
    print(f"Min area: {min_area} | Learning rate: {learning_rate}")

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        mask, annotated = detector.process_frame(frame)
        stats = detector.get_motion_stats(mask)

        # Overlay stats
        info_text = (
            f"Method: {method.upper()} | "
            f"Motion: {stats['motion_percentage']:.1f}% | "
            f"Regions: {stats['num_motion_regions']} | "
            f"MinArea: {min_area}"
        )
        cv2.putText(
            annotated, info_text, (10, 30),
            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2,
        )

        # Show the foreground mask in a separate window
        cv2.imshow('Foreground Mask', mask)
        cv2.imshow('Motion Detection', annotated)

        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break
        elif key == ord('+') or key == ord('='):
            # Increase min_area to reduce sensitivity
            min_area = min(min_area + 200, 5000)
            detector.min_area = min_area
            print(f"Min area increased to: {min_area}")
        elif key == ord('-') or key == ord('_'):
            # Decrease min_area to increase sensitivity
            min_area = max(min_area - 200, 100)
            detector.min_area = min_area
            print(f"Min area decreased to: {min_area}")
        elif key == ord('r'):
            # Reset background model
            detector.reset()
            print("Background model reset!")

    cap.release()
    cv2.destroyAllWindows()
    print("Webcam motion detection stopped.")


# Main: quick CLI test


if __name__ == '__main__':
    import argparse

    parser = argparse.ArgumentParser(description='Motion Detection CLI')
    parser.add_argument('--source', type=str, default='webcam',
                        help='Source: "webcam" or path to video file')
    parser.add_argument('--method', type=str, default='mog2',
                        choices=['mog2', 'knn', 'frame_diff', 'adaptive'],
                        help='Background subtraction method')
    parser.add_argument('--min-area', type=int, default=800,
                        help='Minimum contour area for motion detection (higher = fewer false positives)')
    parser.add_argument('--learning-rate', type=float, default=-1,
                        help='Background learning rate (-1=auto, 0.01=fast, 0.001=stable)')
    parser.add_argument('--output', type=str, default='output_motion.avi',
                        help='Output video path (for video file input)')
    parser.add_argument('--no-display', action='store_true',
                        help='Do not display video window (for video file processing)')

    args = parser.parse_args()

    if args.source == 'webcam':
        process_webcam(
            method=args.method,
            min_area=args.min_area,
            learning_rate=args.learning_rate,
        )
    else:
        result = process_video(
            input_path=args.source,
            output_path=args.output,
            method=args.method,
            min_area=args.min_area,
            display=not args.no_display,
        )
        print(f"\nProcessing complete!")
        print(f"  Total frames: {result['total_frames']}")
        print(f"  Avg motion %: {result['avg_motion_percentage']}")
        print(f"  Avg motion regions: {result['avg_motion_regions']}")
        print(f"  Achieved FPS: {result['fps']}")
