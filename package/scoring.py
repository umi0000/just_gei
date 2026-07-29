"""Scoring engine: similarities + beat timing errors + trajectory consistency.

Combines three signals to produce a per-frame score for the player:

  1. Pose similarity: cosine sim between the player's ProtoGCN window embedding
     and the reference move's prototype embeddings. ∈ [0,1].
  2. Beat timing error: |current_play_time - target_beat_time|, mapped onto a
     score ∈ [0,1] inside the per-move tolerance window ``scoring_window_sec``.
  3. Trajectory consistency: lightweight check that the player's joint
     trajectory in the recent window matches the direction of a reference
     trajectory (if one was provided). Returns [0,1].

The total ``FrameScore`` is a weighted combination of these three values
(``FrameScore.similarity`` etc.) and a synthetic ``FrameScore.total`` ∈ [0,1].
Passing below ``pass_threshold`` means the player missed the move and combo
resets.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np

from .lib.skeleton_extractor import SkeletonExtractor
from .lib.dataset import mirror_preprocessed_sequence, preprocess_for_model
from .lib.protogcn_model import ProtoGCN
from .chart import Chart, ChartMove
from .move_tables import MoveTable, MoveLibrary, embed_sequence_variants


@dataclass
class FrameScore:
    """One evaluation of one player window against one move."""

    similarity: float
    beat_error_sec: float
    beat_score: float
    trajectory_score: float
    total: float
    action: str = ""
    detected_action: str = ""
    detected_similarity: float = 0.0
    pose_quality: float = 0.0
    timing_gate: float = 0.0
    trajectory_available: bool = False
    mirror_enabled: bool = True
    matched_mirror: bool = False
    played_time_sec: float = 0.0
    debug_reason: str = ""

    def as_tuple(self) -> Tuple[float, float, float, float, float, str]:
        return (self.similarity, self.beat_error_sec, self.beat_score,
                self.trajectory_score, self.total, self.action)


class ScoreEngine:
    """Compute per-move scores and maintain the running combo / total score.

    Parameters
    ----------
    chart : Chart
    move_library : MoveLibrary
        Reference moves.
    model : ProtoGCN
        The same backbone instance used to build the move library.
    weights : tuple of float
        (similarity, beat_score, trajectory_score) weights. Sums should match 1,
        if not they are re-normalized.
    pass_threshold : float
        Minimum ``total`` score for a move to be considered hit (else combo resets).
    """

    def __init__(
        self,
        chart: Chart,
        move_library: MoveLibrary,
        model: ProtoGCN,
        weights: Tuple[float, float, float] = (0.6, 0.25, 0.15),
        pass_threshold: float = 0.5,
        target_len: int = 60,
        in_channels: int = 2,
        mirror_enabled: bool = True,
    ) -> None:
        self.chart = chart
        self.library = move_library
        self.model = model
        self.target_len = target_len
        self.in_channels = in_channels
        self.mirror_enabled = bool(mirror_enabled)
        self.pass_threshold = pass_threshold
        w = np.asarray(weights, dtype=np.float32)
        self.weights = w / w.sum() if w.sum() > 0 else w
        self._last_window: Optional[np.ndarray] = None
        self._last_embedding: Optional[np.ndarray] = None

    # ------------------------------------------------------------------
    # Per-move score.
    # ------------------------------------------------------------------

    def score_move(
        self,
        skeleton_window: np.ndarray,   # (T<=target_len, V, C) raw player window
        played_time_sec: float,
        move: ChartMove,
        reference_trajectory: Optional[np.ndarray] = None,
    ) -> FrameScore:
        """Score the player's window against a ChartMove.

        Parameters
        ----------
        skeleton_window : (T, V, C)
            Most recent T player frames ending around ``played_time_sec``.
        played_time_sec : float
            Wall-clock play time when scoring.
        move : ChartMove
            Reference move.
        reference_trajectory : optional np.ndarray, shape (T, 4)
            Sequence of (head_x, head_y, left_wrist_x, left_wrist_y) for the
            reference trajectory. Helpful if you want the trajectory axis to be
            non-trivial; otherwise the trajectory score defaults to 1.0.

        Returns
        -------
        FrameScore
        """
        variants = None
        embeddings = None
        detected_action = ""
        detected_similarity = 0.0
        if self.library.moves:
            variants, embeddings = embed_sequence_variants(
                skeleton_window,
                self.model,
                self.target_len,
                self.in_channels,
                mirror=self.mirror_enabled,
            )
            ranked = self.library.match(embeddings)
            if ranked:
                detected_action, detected_similarity = ranked[0]
            self._last_window = skeleton_window
            self._last_embedding = embeddings[0]

        mt: Optional[MoveTable] = self.library.moves.get(move.move_name)
        proto_idx = -1
        query_idx = 0
        matched_mirror = False
        if mt is None or embeddings is None:
            sim = 0.0
        else:
            proto_idx, query_idx, sim = mt.best_match_indices(embeddings)
            matched_mirror = self.mirror_enabled and query_idx == 1
        # Beat timing error -> score.
        beat_err = abs(played_time_sec - move.beat_sec)
        if move.scoring_window_sec <= 0.0001:
            beat_err = min(beat_err, move.scoring_window_sec)
        bend_score = max(0.0, 1.0 - beat_err / max(move.scoring_window_sec, 1e-6))

        # Use the retained prototype trajectory when available.  Missing
        # trajectory data is excluded instead of granting a free perfect score.
        trajectory_available = reference_trajectory is not None
        player_for_trajectory = skeleton_window
        if (
            reference_trajectory is None
            and mt is not None
            and variants is not None
            and 0 <= proto_idx < len(mt.prototype_sequences)
        ):
            reference_sequence = mt.prototype_sequences[proto_idx]
            if matched_mirror:
                reference_sequence = mirror_preprocessed_sequence(reference_sequence)
            reference_trajectory = trajectory_from_skeleton(reference_sequence)
            player_for_trajectory = variants[query_idx]
            trajectory_available = True
        if trajectory_available:
            traj_score = _trajectory_consistency(
                player_for_trajectory, reference_trajectory
            )
        else:
            traj_score = 0.0

        motion_weight = float(self.weights[0])
        trajectory_weight = float(self.weights[2]) if trajectory_available else 0.0
        motion_denominator = motion_weight + trajectory_weight
        pose_quality = (
            (motion_weight * sim + trajectory_weight * traj_score) / motion_denominator
            if motion_denominator > 0
            else 0.0
        )
        # A perfect action at the very edge of its timing window must still miss;
        # otherwise the old additive score allowed completely off-beat hits.
        timing_gate = 0.25 + 0.75 * bend_score
        total = float(np.clip(pose_quality * timing_gate, 0.0, 1.0))
        return FrameScore(
            similarity=float(sim),
            beat_error_sec=float(beat_err),
            beat_score=float(bend_score),
            trajectory_score=float(traj_score),
            total=total,
            action=move.move_name,
            detected_action=detected_action,
            detected_similarity=float(detected_similarity),
            pose_quality=float(pose_quality),
            timing_gate=float(timing_gate),
            trajectory_available=bool(trajectory_available),
            mirror_enabled=bool(self.mirror_enabled),
            matched_mirror=bool(matched_mirror),
            played_time_sec=float(played_time_sec),
        )

    # ------------------------------------------------------------------
    # Streaming state (combo etc.) should be maintained by the runtime
    # instead. This separates the engine from the playback loop.
    # ------------------------------------------------------------------


def _trajectory_consistency(
    player_window: np.ndarray,
    reference_trajectory: np.ndarray,
) -> float:
    """Compare two short trajectories by cosine similarity of the
    flattened displacement vectors.

    The reference trajectory is a 2D array of shape ``(T, K)`` where K is the
    number of trajectory channels (typically a small subset of joints).
    For the comparison, the player window is projected to the same channels, the
    raw positions are differenced (Δ), then the cosine similarity of the
    flattened Δ arrays is returned.
    """
    if player_window is None or reference_trajectory is None:
        return 0.0
    if player_window.ndim != 3 or reference_trajectory.ndim != 2:
        return 0.0
    T_ref, K_ref = reference_trajectory.shape
    K = min(K_ref, player_window.shape[1] * player_window.shape[2])

    # Use (head + left wrist + right wrist) joints if the player window is a
    # MediaPipe skeleton (33 joints). Index mapping of those follows:
    head_idx = 0
    lwrist_idx = 15
    rwrist_idx = 16
    selected = player_window[:, [head_idx, lwrist_idx, rwrist_idx], :2]  # (T, 3, 2)
    selected = selected.reshape(selected.shape[0], -1)  # (T, 6)

    # If lengths differ, pad / truncate to common length.
    T_player = selected.shape[0]
    min_T = min(T_player, T_ref)
    player_delta = np.diff(selected[: min_T], axis=0).flatten()
    ref_delta = np.diff(reference_trajectory[: min_T], axis=0).flatten()
    p_norm = np.linalg.norm(player_delta) + 1e-8
    r_norm = np.linalg.norm(ref_delta) + 1e-8
    return float(np.clip(np.dot(player_delta, ref_delta) / (p_norm * r_norm), 0.0, 1.0))


def trajectory_from_skeleton(sequence: np.ndarray) -> np.ndarray:
    """Helper: produce a (T, 6) trajectory from a skeleton sequence by
    passing through head + wrist positions.
    """
    head_idx = 0
    lwrist_idx = 15
    rwrist_idx = 16
    out = np.array([head_idx, lwrist_idx, rwrist_idx])  # 3 rows.
    selected = sequence[:, [head_idx, lwrist_idx, rwrist_idx], :2]  # (T, 3, 2)
    return selected.reshape(selected.shape[0], -1)  # (T, 6)
