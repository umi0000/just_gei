"""Skeleton sequence extraction using MediaPipe Pose Landmarker.

Provides a single class :class:`SkeletonExtractor` that reads a video,
runs the MediaPipe Pose Landmarker on each frame, and returns a skeleton
sequence of shape ``(T, V, C)`` where T is the number of frames with a
detected pose, V is the number of body landmarks (33), and C is the
coordinate dimension (3: x, y, visibility).

A single combined vertex/edge feature tensor can be exported for direct use
with the ProtoGCN graph.
"""

from __future__ import annotations

import os
from typing import List, Optional, Tuple

import cv2
import numpy as np
import mediapipe as mp
from mediapipe.tasks.python import vision

# Default path to the bundled MediaPipe Pose Landmarker model.
# Resolves to: <project_root>/models/pose_landmarker.task
# Layout: this file is at <project_root>/package/lib/skeleton_extractor.py
_DEFAULT_MODEL = os.path.join(
    os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
    "models",
    "pose_landmarker.task",
)

NUM_LANDMARKS = 33
COORD_DIM = 3  # x, y, visibility

# Pairs of landmark indices that form the human skeleton edges (MediaPipe Po &&
# Uses the standard MediaPipe PoseLandmarksConnections.POSE_LANDMARKS list.
POSE_EDGES: List[Tuple[int, int]] = [
    (0, 1), (1, 2), (2, 3), (3, 7),
    (0, 4), (4, 5), (5, 6), (6, 8),
    (9, 10),
    (11, 12), (11, 13), (13, 15), (15, 17), (15, 19), (15, 21), (17, 19),
    (12, 14), (14, 16), (16, 18), (16, 20), (16, 22), (18, 20),
    (11, 23), (12, 24), (23, 24),
    (23, 25), (25, 27), (27, 29), (29, 31), (27, 31),
    (24, 26), (26, 28), (28, 30), (30, 32), (28, 32),
]


class SkeletonExtractor:
    """Extract normalized skeleton sequences from a video file.

    Parameters
    ----------
    model_path : str
        Path to the Pose Landmarker ``.task`` model file.
        Defaults to the bundled ``models/pose_landmarker.task``.
    num_poses : int
        Maximum number of poses to detect per frame. Set to 1 for a single
        subject.
    min_pose_detection_confidence : float
        Minimum confidence value ([0.0, 1.0]) for pose detection to be
        considered successful.
    min_pose_presence_confidence, min_tracking_confidence : float
        Tracker thresholds as per the MediaPipe Tasks API.

    Attributes
    ----------
    landmarker : mediapipe PoseLandmarker
        The underlying MediaPipe landmarker instance.
    """

    def __init__(
        self,
        model_path: Optional[str] = None,
        num_poses: int = 1,
        min_pose_detection_confidence: float = 0.5,
        min_pose_presence_confidence: float = 0.5,
        min_tracking_confidence: float = 0.5,
    ) -> None:
        path = model_path or _DEFAULT_MODEL
        if not os.path.exists(path):
            raise FileNotFoundError(
                f"Pose Landmarker model not found: {path}. "
                "Download it from "
                "https://storage.googleapis.com/mediapipe-models/pose_landmarker/"
                "pose_landmarker_lite/float16/latest/pose_landmarker_lite.task"
            )

        options = vision.PoseLandmarkerOptions(
            base_options=mp.tasks.BaseOptions(model_asset_path=path),
            running_mode=vision.RunningMode.VIDEO,
            num_poses=num_poses,
            min_pose_detection_confidence=min_pose_detection_confidence,
            min_pose_presence_confidence=min_pose_presence_confidence,
            min_tracking_confidence=min_tracking_confidence,
        )
        self.landmarker: vision.PoseLandmarker = vision.PoseLandmarker.create_from_options(options)
        self.num_poses = num_poses

    def close(self) -> None:
        """Release the underlying landmarker resources."""
        try:
            self.landmarker.close()
        except Exception:
            pass

    def __enter__(self) -> "SkeletonExtractor":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    def extract_from_video(
        self,
        video_path: str,
        max_frames: Optional[int] = None,
        downsample: int = 1,
        show_progress: bool = False,
        visualize_to: Optional[str] = None,
        return_frame_indices: bool = False,
    ) -> tuple:
        """Extract skeleton sequence from a video file.

        Parameters
        ----------
        video_path : str
            Path to the input video file.
        max_frames : int, optional
            Optionally limit processing to the first ``max_frames`` frames.
        downsample : int
            Use every ``N``-th frame. Useful for long videos. Default 1.
        show_progress : bool
            If True, print progress every ~100 frames.
        visualize_to : str, optional
            If given, path to write an annotated video showing landmarks.
            Returns nothing related values change.
        return_frame_indices : bool
            If True, also return a 1D array mapping each saved skeleton row to
            its frame index on the returned-fps timeline.

        Returns
        -------
        sequence : np.ndarray, shape (T, NUM_LANDMARKS, COORD_DIM)
            Skeleton sequence. T is the number of frames with a valid pose.
            Frames without a detected pose are skipped.
        fps : float
            Effective frames per second after downsampling.
        frame_indices : np.ndarray, optional
            Frame index on the returned-fps timeline for each returned skeleton
            row. Returned only when ``return_frame_indices`` is True.
        """
        if not os.path.exists(video_path):
            raise FileNotFoundError(f"Video not found: {video_path}")

        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            raise IOError(f"Failed to open video: {video_path}")
        orig_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0

        out_writer = None
        if visualize_to:
            frame_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 640)
            frame_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 480)
            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            out_writer = cv2.VideoWriter(visualize_to, fourcc, orig_fps, (frame_w, frame_h))

        sequence: List[np.ndarray] = []
        frame_indices: List[int] = []
        frame_index = 0
        saved_index = 0
        try:
            while True:
                ok, frame = cap.read()
                if not ok:
                    break
                if max_frames is not None and saved_index >= max_frames:
                    break

                if frame_index % downsample == 0:
                    skeleton = self._extract_frame(frame, orig_fps, frame_index)
                    if skeleton is not None:
                        sequence.append(skeleton)
                        frame_indices.append(frame_index // max(1, downsample))
                        saved_index += 1

                    if out_writer is not None:
                        out_writer.write(self._draw_skeleton(frame, skeleton))

                if show_progress and (frame_index + 1) % 100 == 0:
                    print(f"  ...processed {frame_index + 1} frames, "
                          f"{saved_index} with pose")
                frame_index += 1
        finally:
            cap.release()
            if out_writer is not None:
                out_writer.release()

        if not sequence:
            empty = np.empty((0, NUM_LANDMARKS, COORD_DIM), dtype=np.float32)
            fps = orig_fps / max(1, downsample)
            if return_frame_indices:
                return empty, fps, np.empty((0,), dtype=np.int64)
            return empty, fps

        result = np.stack(sequence, axis=0).astype(np.float32)
        fps = orig_fps / max(1, downsample)
        if return_frame_indices:
            return result, fps, np.asarray(frame_indices, dtype=np.int64)
        return result, fps

    def _extract_frame(self, frame: np.ndarray, fps: float, frame_idx: int) -> Optional[np.ndarray]:
        """Extract 33-landmark skeleton from a single BGR frame.

        Returns
        -------
        np.ndarray, shape (NUM_LANDMARKS, COORD_DIM) or None if no pose detected.
        """
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=frame_rgb)
        timestamp_ms = int(frame_idx / max(fps, 1.0) * 1000)
        try:
            result = self.landmarker.detect_for_video(mp_image, timestamp_ms)
        except Exception:
            return None

        if not result.pose_landmarks:
            return None

        poses = result.pose_landmarks
        if len(poses) == 0:
            return None

        landmarks = poses[0]
        skeleton = np.zeros((NUM_LANDMARKS, COORD_DIM), dtype=np.float32)
        for i, lm in enumerate(landmarks[:NUM_LANDMARKS]):
            # MediaPipe normalized coords [0,1]; visibility in [0,1].
            skeleton[i, 0] = lm.x
            skeleton[i, 1] = lm.y
            skeleton[i, 2] = lm.visibility if hasattr(lm, "visibility") else 1.0
        return skeleton

    def _draw_skeleton(self, frame: np.ndarray, skeleton: Optional[np.ndarray]) -> np.ndarray:
        """Draw skeleton overlay on a BGR frame (for visualization only)."""
        if skeleton is None:
            return frame
        h, w = frame.shape[:2]
        overlay = frame.copy()
        points = []
        for i in range(NUM_LANDMARKS):
            x = int(skeleton[i, 0] * w)
            y = int(skeleton[i, 1] * h)
            vis = skeleton[i, 2]
            if vis > 0.3:
                cv2.circle(overlay, (x, y), 3, (0, 255, 0), -1)
                points.append((x, y))
            else:
                points.append(None)

        for a, b in POSE_EDGES:
            if points[a] is not None and points[b] is not None:
                cv2.line(overlay, points[a], points[b], (0, 255, 255), 1)
        return overlay
