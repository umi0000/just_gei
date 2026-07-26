"""Game runtime: webcam pose -> normalize -> embedding -> chart compare.

Main loop:
  * Open webcam via OpenCV.
  * Run MediaPipe Pose over each incoming frame (color -> landmarks).
  * Keep a rolling window of the last few frames and feed ProtoGCN embed.
  * For each ChartMove whose scoring window overlaps "now" (current player
    time), compute FrameScore via :class:`ScoreEngine`.
  * Maintain combo, total score, and produce simple visual feedback.

Renders with :mod:`player_ui`.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional, Tuple

import cv2
import numpy as np
import time as time_module

from .lib.skeleton_extractor import SkeletonExtractor
from .lib.dataset import preprocess_for_model
from .lib.protogcn_model import ProtoGCN
from .chart import Chart, ChartMove
from .move_tables import MoveLibrary
from .scoring import ScoreEngine, FrameScore


@dataclass
class GameStats:
    """Mutable running stats."""

    score: float = 0.0
    combo: int = 0
    best_combo: int = 0
    n_hit: int = 0
    n_miss: int = 0
    n_total_moves: int = 0
    judged: List[bool] = field(default_factory=list)

    def reset(self, n_moves: int) -> None:
        self.score = 0.0
        self.combo = 0
        self.best_combo = 0
        self.n_hit = 0
        self.n_miss = 0
        self.n_total_moves = n_moves
        self.judged = []

    def register(self, frame_score: FrameScore, threshold: float) -> None:
        self.judged.append(frame_score.total >= threshold)
        if frame_score.total >= threshold:
            self.score += frame_score.total * 100.0 * (1 + 0.05 * self.combo)
            self.combo += 1
            self.best_combo = max(self.best_combo, self.combo)
            self.n_hit += 1
        else:
            self.combo = 0
            self.n_miss += 1


class GameRuntime:
    """Drive the play loop and run scoring per-frame."""

    def __init__(
        self,
        chart: Chart,
        move_library: MoveLibrary,
        model: ProtoGCN,
        cam_index: int = 0,
        window_frames: int = 60,
        pass_threshold: float = 0.5,
        weights: Tuple[float, float, float] = (0.6, 0.25, 0.15),
        extractor: Optional[SkeletonExtractor] = None,
        visualize: bool = True,
    ) -> None:
        self.chart = chart
        self.move_library = move_library
        self.model = model
        self.cam_index = cam_index
        self.window_frames = window_frames
        self.pass_threshold = pass_threshold
        self.extractor_owned = extractor is None
        self.extractor = extractor or SkeletonExtractor()
        self.score_engine = ScoreEngine(
            chart=chart, move_library=move_library, model=model,
            weights=weights, pass_threshold=pass_threshold,
            target_len=model.embed_dim if hasattr(model, "embed_dim") else 128,
            # Use dummy in_channels=2 since ProtoGCN was built with that by default.
            in_channels=2,
        )
        self.stats = GameStats()
        self.stats.reset(len(chart.moves))
        self.visualize = visualize
        self._roll: List[np.ndarray] = []
        self._start_time = 0.0
        self._frame_count = 0
        self._pose_count = 0
        self._last_skeleton: Optional[np.ndarray] = None
        self._last_frame_score: Optional[FrameScore] = None
        # Pending moves: index of each ChartMove not yet scored.
        self._pending = list(range(len(chart.moves)))
        # Per-move last evaluated time (to debounce).
        self._last_evaluated: dict = {}

    def close(self) -> None:
        if self.extractor_owned:
            self.extractor.close()

    # ------------------------------------------------------------------
    # Public entry-point.
    # ------------------------------------------------------------------

    def run(self, max_seconds: Optional[float] = None) -> GameStats:
        """Run the game loop. Returns final :class:`GameStats`."""
        cap = cv2.VideoCapture(self.cam_index)
        if not cap.isOpened():
            raise RuntimeError(f"Could not open webcam #{self.cam_index}")

        self._start_time = time_module.time()
        try:
            while True:
                now = time_module.time() - self._start_time
                if max_seconds is not None and now > max_seconds:
                    break

                ok, frame = cap.read()
                if not ok:
                    break

                # Extract one frame's skeleton.
                # NOTE: SkeletonExtractor.extract_from_video is the heavy API; here we
                # mimic it for a single frame.
                skeleton = self._extract_frame_skeleton(frame, frame_index=int(now * 30))
                self._frame_count += 1
                self._last_skeleton = skeleton

                # Add to rolling buffer (only frames with valid poses).
                if skeleton is not None:
                    self._pose_count += 1
                    self._roll.append(skeleton)
                    if len(self._roll) > self.window_frames:
                        self._roll.pop(0)

                # Evaluate any pending ChartMove whose scoring window is "now"
                # (the player should be hitting it at this moment).
                if len(self._roll) >= 5:
                    window = np.stack(self._roll, axis=0)
                    next_pending = []
                    for idx in self._pending:
                        mv = self.chart.moves[idx]
                        # Skip if we're still before the window's hit - which means
                        # we're缺血 within scoring_window_sec ahead of the target hit.
                        if now < mv.beat_sec - mv.scoring_window_sec:
                            next_pending.append(idx)
                            continue
                        # If we're already past the window, judge with whatever
                        # we have right now.
                        in_window = now <= mv.beat_sec + mv.scoring_window_sec
                        # Only judge at the moment of the beat (so the player has
                        # the full window to play the move), to avoid duplicate
                        # judging we throttle:
                        if (idx in self._last_evaluated
                             and (now - self._last_evaluated[idx]) < 0.1):
                            continue
                        score = self.score_engine.score_move(window, now, mv)
                        self._last_frame_score = score
                        self.stats.register(score, threshold=self.pass_threshold)
                        self._last_evaluated[idx] = now
                        if not in_window:
                            # Past the window -> this move is done.
                            continue
                        # Still in window -> allow re-judge next iteration.
                        next_pending.append(idx)
                    self._pending = next_pending

                if self.visualize:
                    self._draw(frame, now)
                    cv2.imshow("JustDanceLike - play", frame)
                    k = cv2.waitKey(1) & 0xFF
                    if k == ord("q") or k == 0x1B:
                        break
        finally:
            cap.release()
            if self.visualize:
                cv2.destroyAllWindows()
            self.close()
        return self.stats

    # ------------------------------------------------------------------
    # Internal helpers.
    # ------------------------------------------------------------------

    def _extract_frame_skeleton(self, frame: np.ndarray, frame_index: int) -> Optional[np.ndarray]:
        """One-frame synchronous pose extraction via the underlying extractor."""
        try:
            return self.extractor._extract_frame(frame, 30.0, frame_index)
        except Exception:
            return None

    def _draw(self, frame: np.ndarray, now: float) -> None:
        h, w = frame.shape[:2]
        if self._last_skeleton is not None:
            frame[:] = self.extractor._draw_skeleton(frame, self._last_skeleton)

        # HUD background.
        cv2.rectangle(frame, (0, 0), (w, 105), (0, 0, 0), -1)
        cv2.putText(frame, f"Score: {int(self.stats.score):>6}  Combo: {self.stats.combo:>3}",
                     (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2, cv2.LINE_AA)
        cv2.putText(frame, f"t={now:5.2f}s  move {len(self.stats.judged)}/{self.stats.n_total_moves}",
                     (10, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1, cv2.LINE_AA)
        pose_ok = self._last_skeleton is not None
        pose_rate = 100.0 * self._pose_count / max(1, self._frame_count)
        pose_color = (60, 220, 60) if pose_ok else (60, 60, 255)
        cv2.putText(frame, f"{'POSE OK' if pose_ok else 'NO POSE'}  "
                         f"frames={self._pose_count}/{self._frame_count} ({pose_rate:4.1f}%)  "
                         f"window={len(self._roll)}/{self.window_frames}",
                    (10, 75), cv2.FONT_HERSHEY_SIMPLEX, 0.5, pose_color, 1, cv2.LINE_AA)
        if self._last_frame_score is not None:
            fs = self._last_frame_score
            verdict = "HIT" if fs.total >= self.pass_threshold else "MISS"
            cv2.putText(frame, f"last {verdict}: {fs.action}  total={fs.total:.2f}  "
                             f"sim={fs.similarity:.2f}  beat={fs.beat_score:.2f}",
                        (10, 100), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1, cv2.LINE_AA)

        # Upcoming move preview.
        next_moves = [
            (i, mv) for i, mv in enumerate(self.chart.moves)
            if mv.beat_sec >= now and mv.move_name in self.move_library.moves
        ][:3]
        if next_moves:
            for k, (i, mv) in enumerate(next_moves):
                color = (0, 200, 255) if k == 0 else (120, 120, 120)
                cv2.putText(frame, f"{mv.move_name} @ {_frame_to_timecode(mv.beat_sec)}",
                            (10, 130 + 25 * k), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                            color, 1, cv2.LINE_AA)


def _frame_to_timecode(seconds: float) -> str:
    m = int(seconds // 60)
    s = int(seconds % 60)
    return f"{m:02d}:{s:02d}"
