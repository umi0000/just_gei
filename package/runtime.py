"""Game runtime: webcam pose -> normalize -> embedding -> chart compare.

Main loop:
  * Open webcam via OpenCV.
  * Run MediaPipe Pose over each incoming frame (color -> landmarks).
  * Keep a rolling window of the last few frames and feed ProtoGCN embed.
  * For each ChartMove whose scoring window overlaps "now" (current player
    time), compute FrameScore via :class:`ScoreEngine`.
  * Maintain combo, total score, and produce simple visual feedback.
  * Optionally play chart audio and use the audio clock for scoring.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import List, Optional, Tuple

import cv2
import numpy as np
import time as time_module

from .lib.skeleton_extractor import SkeletonExtractor
from .lib.dataset import preprocess_for_model
from .lib.protogcn_model import ProtoGCN
from .audio_playback import AudioPlaybackError, AudioPlayer, resolve_audio_path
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
        audio_enabled: bool = True,
        audio_volume: float = 1.0,
        audio_device: Optional[str] = None,
    ) -> None:
        self.chart = chart
        self.move_library = move_library
        self.model = model
        self.move_library.validate_model(model)
        self.cam_index = cam_index
        self.window_frames = window_frames
        self.pass_threshold = pass_threshold
        self.extractor_owned = extractor is None
        self.extractor = extractor or SkeletonExtractor()
        self.score_engine = ScoreEngine(
            chart=chart, move_library=move_library, model=model,
            weights=weights, pass_threshold=pass_threshold,
            target_len=move_library.target_len,
            in_channels=move_library.in_channels,
        )
        self.stats = GameStats()
        self.stats.reset(len(chart.moves))
        self.visualize = visualize
        self.audio_enabled = audio_enabled
        self.audio_volume = audio_volume
        self.audio_device = audio_device
        self._audio_player: Optional[AudioPlayer] = None
        self._audio_status = "off"
        self._roll: List[Tuple[float, np.ndarray]] = []
        self._start_time = 0.0
        self._frame_count = 0
        self._pose_count = 0
        self._last_skeleton: Optional[np.ndarray] = None
        self._last_frame_score: Optional[FrameScore] = None
        # Pending moves: index of each ChartMove not yet scored.
        self._pending = list(range(len(chart.moves)))
        # Per-move last evaluated time (to debounce).
        self._last_evaluated: dict = {}
        self._best_scores: dict[int, FrameScore] = {}
        longest_move = max(
            (move.duration_sec for move in move_library.moves.values()),
            default=move_library.target_len / 30.0,
        )
        self._buffer_duration_sec = max(1.0, longest_move + 0.5)

    def close(self) -> None:
        if self._audio_player is not None:
            self._audio_player.close()
            self._audio_player = None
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
        self._start_audio()
        try:
            while True:
                now = self._current_play_time()
                if max_seconds is not None and now > max_seconds:
                    break
                if self._audio_finished(now):
                    break

                ok, frame = cap.read()
                if not ok:
                    break

                # Extract one frame's skeleton.
                # NOTE: SkeletonExtractor.extract_from_video is the heavy API; here we
                # mimic it for a single frame.
                skeleton = self._extract_frame_skeleton(frame, frame_index=self._frame_count)
                self._frame_count += 1
                self._last_skeleton = skeleton

                # Add to rolling buffer (only frames with valid poses).
                if skeleton is not None:
                    self._pose_count += 1
                    self._append_pose(now, skeleton)

                self._update_scoring(now)

                if self.visualize:
                    self._draw(frame, now)
                    cv2.imshow("JustDanceLike - play", frame)
                    k = cv2.waitKey(1) & 0xFF
                    if k == ord(" ") and self._audio_player is not None:
                        self._toggle_audio(now)
                    elif k == ord("q") or k == 0x1B:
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

    def _append_pose(self, now: float, skeleton: np.ndarray) -> None:
        self._roll.append((float(now), skeleton))
        cutoff = now - self._buffer_duration_sec
        self._roll = [(timestamp, pose) for timestamp, pose in self._roll if timestamp >= cutoff]
        max_frames = max(self.window_frames * 3, self.move_library.target_len * 2)
        if len(self._roll) > max_frames:
            self._roll = self._roll[-max_frames:]

    def _window_for_move(self, now: float, move: ChartMove) -> Optional[np.ndarray]:
        table = self.move_library.moves.get(move.move_name)
        duration = (
            table.duration_sec
            if table is not None
            else self.move_library.target_len / 30.0
        )
        poses = [pose for timestamp, pose in self._roll if now - duration <= timestamp <= now]
        if len(poses) < 5:
            return None
        return np.stack(poses, axis=0)

    def _update_scoring(self, now: float) -> None:
        """Evaluate throughout each hit window and register its best score once."""
        next_pending = []
        for idx in self._pending:
            move = self.chart.moves[idx]
            window_start = move.beat_sec - move.scoring_window_sec
            window_end = move.beat_sec + move.scoring_window_sec
            if now < window_start:
                next_pending.append(idx)
                continue

            if now <= window_end:
                next_pending.append(idx)
                last_evaluated = self._last_evaluated.get(idx)
                if last_evaluated is not None and now - last_evaluated < 0.1:
                    continue
                window = self._window_for_move(now, move)
                if window is None:
                    continue
                score = self.score_engine.score_move(window, now, move)
                self._last_evaluated[idx] = now
                self._last_frame_score = score
                previous = self._best_scores.get(idx)
                if previous is None or score.total > previous.total:
                    self._best_scores[idx] = score
                continue

            best = self._best_scores.pop(idx, None)
            if best is None:
                best = FrameScore(
                    similarity=0.0,
                    beat_error_sec=move.scoring_window_sec,
                    beat_score=0.0,
                    trajectory_score=0.0,
                    total=0.0,
                    action=move.move_name,
                )
            self._last_frame_score = best
            self.stats.register(best, threshold=self.pass_threshold)
            self._last_evaluated.pop(idx, None)
        self._pending = next_pending

    def _start_audio(self) -> None:
        self._audio_status = "off"
        if not self.audio_enabled or not self.chart.audio_path:
            return
        audio_path = resolve_audio_path(self.chart.audio_path, self.chart.chart_path)
        if not os.path.exists(audio_path):
            print(f"WARN: audio file not found, running without music: {audio_path}")
            return
        try:
            self._audio_player = AudioPlayer(
                audio_path, volume=self.audio_volume, device=self.audio_device
            )
            self._audio_player.play(0.0)
            self._audio_status = "playing"
            print(
                f"Playing audio: {audio_path} "
                f"({self._audio_player.sample_rate} Hz, {self._audio_player.device_name})"
            )
        except AudioPlaybackError as e:
            print("WARN: audio playback disabled:", e)
            if self._audio_player is not None:
                self._audio_player.close()
                self._audio_player = None
            self._audio_status = "off"

    def _current_play_time(self) -> float:
        if self._audio_player is not None:
            return self._audio_player.current_time_sec
        return time_module.time() - self._start_time

    def _audio_finished(self, now: float) -> bool:
        if self._audio_player is None:
            return False
        if self._audio_player.is_playing:
            return False
        duration = self.chart.duration_sec or self._audio_player.duration_sec
        return now >= max(0.0, duration - 0.02)

    def _toggle_audio(self, now: float) -> None:
        if self._audio_player is None:
            return
        try:
            if self._audio_player.is_playing:
                self._audio_player.pause()
                self._audio_status = "paused"
            else:
                self._audio_player.play(now)
                self._audio_status = "playing"
        except AudioPlaybackError as e:
            print("WARN: audio playback disabled:", e)
            self._audio_player.close()
            self._audio_player = None
            self._audio_status = "off"

    def _draw(self, frame: np.ndarray, now: float) -> None:
        h, w = frame.shape[:2]
        if self._last_skeleton is not None:
            frame[:] = self.extractor._draw_skeleton(frame, self._last_skeleton)

        # HUD background.
        cv2.rectangle(frame, (0, 0), (w, 105), (0, 0, 0), -1)
        cv2.putText(frame, f"Score: {int(self.stats.score):>6}  Combo: {self.stats.combo:>3}",
                     (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2, cv2.LINE_AA)
        if self._audio_player is not None:
            self._audio_status = "playing" if self._audio_player.is_playing else "paused"
            if self._audio_player.underflow_count:
                self._audio_status += f" underflow={self._audio_player.underflow_count}"
        cv2.putText(frame, f"t={now:5.2f}s  audio={self._audio_status}  "
                          f"move {len(self.stats.judged)}/{self.stats.n_total_moves}",
                     (10, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1, cv2.LINE_AA)
        pose_ok = self._last_skeleton is not None
        pose_rate = 100.0 * self._pose_count / max(1, self._frame_count)
        pose_color = (60, 220, 60) if pose_ok else (60, 60, 255)
        cv2.putText(frame, f"{'POSE OK' if pose_ok else 'NO POSE'}  "
                         f"frames={self._pose_count}/{self._frame_count} ({pose_rate:4.1f}%)  "
                         f"window={len(self._roll)} poses",
                    (10, 75), cv2.FONT_HERSHEY_SIMPLEX, 0.5, pose_color, 1, cv2.LINE_AA)
        if self._last_frame_score is not None:
            fs = self._last_frame_score
            verdict = "HIT" if fs.total >= self.pass_threshold else "MISS"
            detected = fs.detected_action or "unknown"
            cv2.putText(frame, f"last {verdict}: expected={fs.action} detected={detected}  "
                             f"total={fs.total:.2f} sim={fs.similarity:.2f} beat={fs.beat_score:.2f}",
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
