"""Dataset utilities: skeleton normalization and sequence padding/sampling.

These helpers turn raw skeleton sequences of varying lengths into fixed-length
tensors suitable as input to :class:`ProtoGCN`.

Normalization is done relative to the hip-center landmark so that motion is
invariant to the absolute position of the subject in the frame.
"""

from __future__ import annotations

from typing import Tuple

import numpy as np

NUM_LANDMARKS = 33

LEFT_RIGHT_PAIRS = (
    (1, 4), (2, 5), (3, 6), (7, 8),
    (9, 10), (11, 12), (13, 14), (15, 16),
    (17, 18), (19, 20), (21, 22), (23, 24),
    (25, 26), (27, 28), (29, 30), (31, 32),
)


def normalize_skeleton(sequence: np.ndarray) -> np.ndarray:
    """Normalize a skeleton sequence to a standardized coordinate system.

    Steps
    -----
    1. Use the midpoint of the two hip joints (indices 23 and 24) as origin.
    2. Translate so the origin is at (0,0).
    3. Scale by the torso length (right-hip-to-left-shoulder distance averaged
       over the sequence) so the action is independent of person size.
    4. Drop the visibility column after normalization (ProtoGCN consumes only
       normalized (x, y) coordinates to keep the embedding size stable).
    5. The resulting coordinate values are clipped to a reasonable range.

    Parameters
    ----------
    sequence : np.ndarray, shape (T, V, C>=2)
        Skeleton sequence.

    Returns
    -------
    normalized : np.ndarray, shape (T, V, 2)
    """
    if sequence.ndim != 3:
        raise ValueError(f"Expected (T, V, C), got shape {sequence.shape}")
    T, V, C = sequence.shape
    if V != NUM_LANDMARKS:
        raise ValueError(f"Expected {NUM_LANDMARKS} joints, got {V}")
    if C < 2:
        raise ValueError("Coord dim C must be at least 2 (x, y)")

    out = sequence[:, :, :2].astype(np.float32).copy()

    # Visibility-weighted translation origin: midpoint of both hips.
    for t in range(T):
        lx = out[t, 23, 0]
        ly = out[t, 23, 1]
        rx = out[t, 24, 0]
        ry = out[t, 24, 1]
        cx = 0.5 * (lx + rx)
        cy = 0.5 * (ly + ry)
        out[t, :, 0] -= cx
        out[t, :, 1] -= cy

    # Scale: average torso length in this sequence.
    # Use distance from hip center to shoulder center (11, 12 midpoint).
    hip_centers = 0.5 * (out[:, 23, :] + out[:, 24, :])  # (T, 2)
    shoulder_centers = 0.5 * (out[:, 11, :] + out[:, 12, :])  # (T, 2)
    torso_lengths = np.linalg.norm(shoulder_centers - hip_centers, axis=1)
    # Sanity floor: avoid zero-divide if pose extraction failed for all frames.
    scale = float(np.median(torso_lengths[torso_lengths > 1e-3])) if np.any(torso_lengths > 1e-3) else 1.0
    out /= max(scale, 1e-3)

    # Clip extreme outliers (occasionally keypoints jump to weird spots).
    np.clip(out, -10.0, 10.0, out=out)
    return out


def pad_or_sample_sequence(sequence: np.ndarray, target_len: int = 60) -> np.ndarray:
    """Resample the time axis to a fixed length ``target_len``.

    If the sequence is shorter than target_len, repeat-pad the last frame.
    If longer, uniformly sub-sample to target_len frames.

    Parameters
    ----------
    sequence : np.ndarray, shape (T, V, C)
    target_len : int
        The T dimension of the returned sequence.

    Returns
    -------
    out : np.ndarray, shape (target_len, V, C)
    """
    T = sequence.shape[0]
    if T == 0:
        raise ValueError("Cannot resample an empty sequence.")

    if T == target_len:
        return sequence.astype(np.float32)

    if T < target_len:
        # Pad by repeating the last frame.
        pad = np.repeat(sequence[-1:], target_len - T, axis=0)
        out = np.concatenate([sequence, pad], axis=0)
    else:
        # Uniformly sample target_len frames from the original sequence.
        indices = np.linspace(0, T - 1, target_len).round().astype(int)
        # Ensure unique and sorted (already sorted, just unique maybe).
        out = sequence[indices]
    return out.astype(np.float32)


def preprocess_for_model(sequence: np.ndarray, target_len: int = 60, in_channels: int = 2) -> np.ndarray:
    """Combined pipeline: normalize + resample + reorder to (T, V, C) float32.

    The output has shape (T=target_len, V=NUM_LANDMARKS, C=in_channels).
    For the default ProtoGCN, in_channels == 2 (x, y after normalization).
    If in_channels == 3, we keep the original visibility flag.
    """
    if sequence.ndim != 3:
        raise ValueError(f"Expected (T, V, C), got {sequence.shape}")
    seq = pad_or_sample_sequence(sequence, target_len=target_len)
    if in_channels == 2:
        seq = normalize_skeleton(seq)
    elif in_channels == 3:
        # Normalize xy but keep the third (visibility) channel.
        xy = normalize_skeleton(seq)
        if seq.shape[2] >= 3:
            vis = seq[:, :, 2:3].astype(np.float32)
            seq = np.concatenate([xy, vis], axis=2)
        else:
            seq = xy
    else:
        raise ValueError("in_channels must be 2 or 3")
    return np.ascontiguousarray(seq, dtype=np.float32)


def mirror_preprocessed_sequence(sequence: np.ndarray) -> np.ndarray:
    """Mirror a hip-centered, preprocessed MediaPipe pose sequence.

    Horizontal coordinates are reflected and semantic left/right landmark
    indices are swapped.  Comparing both orientations makes webcam mirroring
    independent from how the reference video was encoded.
    """
    if sequence.ndim != 3 or sequence.shape[1] != NUM_LANDMARKS:
        raise ValueError(f"Expected (T, {NUM_LANDMARKS}, C), got {sequence.shape}")
    mirrored = np.asarray(sequence, dtype=np.float32).copy()
    mirrored[..., 0] *= -1.0
    source = mirrored.copy()
    for left, right in LEFT_RIGHT_PAIRS:
        mirrored[:, left] = source[:, right]
        mirrored[:, right] = source[:, left]
    return np.ascontiguousarray(mirrored, dtype=np.float32)
