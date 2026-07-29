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
        debug_hud: bool = False,
        debug_terminal: bool = False,
        input_latency_sec: float = 0.0,
        mirror_enabled: bool = True,
    ) -> None:
        self.chart = chart
        self.move_library = move_library
        self.model = model
        self.move_library.validate_model(model)
        self.cam_index = cam_index
        self.window_frames = window_frames
        self.pass_threshold = pass_threshold
        self.mirror_enabled = bool(mirror_enabled)
        self.extractor_owned = extractor is None
        self.extractor = extractor or SkeletonExtractor()
        self.score_engine = ScoreEngine(
            chart=chart, move_library=move_library, model=model,
            weights=weights, pass_threshold=pass_threshold,
            target_len=move_library.target_len,
            in_channels=move_library.in_channels,
            mirror_enabled=self.mirror_enabled,
        )
        self.stats = GameStats()
        self.stats.reset(len(chart.moves))
        self.visualize = visualize
        self.audio_enabled = audio_enabled
        self.audio_volume = audio_volume
        self.audio_device = audio_device
        self.debug_hud = bool(debug_hud)
        self.debug_terminal = bool(debug_terminal)
        self.input_latency_sec = float(input_latency_sec)
        self._audio_player: Optional[AudioPlayer] = None
        self._audio_status = "off"
        self._roll: List[Tuple[float, np.ndarray]] = []
        self._start_time = 0.0
        self._frame_count = 0
        self._pose_count = 0
        self._last_skeleton: Optional[np.ndarray] = None
        self._last_frame_score: Optional[FrameScore] = None
        self._debug_lines: List[str] = []
        self._last_window_info: dict[int, dict] = {}
        self._last_judgement_info: dict = {}
        # Pending moves: index of each ChartMove not yet scored.
        self._pending = list(range(len(chart.moves)))
        # Per-move last evaluated time (to debounce).
        self._last_evaluated: dict = {}
        self._best_scores: dict[int, FrameScore] = {}
        self._max_scoring_window_sec = max(
            (move.scoring_window_sec for move in chart.moves),
            default=0.0,
        )
        longest_chart_move = max(
            (self._duration_for_move(move) for move in chart.moves),
            default=0.0,
        )
        longest_library_move = max(
            (self._duration_for_table(move) for move in move_library.moves.values()),
            default=move_library.target_len / 30.0,
        )
        longest_move = max(longest_chart_move, longest_library_move)
        self._buffer_duration_sec = max(1.0, longest_move + 0.5)
        self._buffer_pose_cap = max(
            self.window_frames * 3,
            self.move_library.target_len * 2,
            int(np.ceil(self._buffer_duration_sec * 90.0)),
        )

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

                score_now = self._scoring_time(now)

                # Add to rolling buffer (only frames with valid poses).
                if skeleton is not None:
                    self._pose_count += 1
                    self._append_pose(score_now, skeleton)

                self._update_scoring(score_now)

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
        if len(self._roll) > self._buffer_pose_cap:
            self._roll = self._roll[-self._buffer_pose_cap:]

    def _window_for_move(self, now: float, move: ChartMove) -> Optional[np.ndarray]:
        window, _ = self._window_for_move_with_info(now, move)
        return window

    def _window_for_move_with_info(
        self,
        now: float,
        move: ChartMove,
    ) -> tuple[Optional[np.ndarray], dict]:
        duration = self._duration_for_move(move)
        duration_beats = self._duration_beats_for_move(move)
        start_time = now - duration
        entries = [
            (timestamp, pose)
            for timestamp, pose in self._roll
            if start_time <= timestamp <= now
        ]
        roll_span = (
            max(0.0, self._roll[-1][0] - self._roll[0][0])
            if len(self._roll) >= 2
            else 0.0
        )
        window_span = (
            max(0.0, entries[-1][0] - entries[0][0])
            if len(entries) >= 2
            else 0.0
        )
        info = {
            "duration_sec": float(duration),
            "duration_beats": float(duration_beats),
            "window_start_sec": float(start_time),
            "window_end_sec": float(now),
            "window_pose_count": len(entries),
            "window_span_sec": float(window_span),
            "roll_pose_count": len(self._roll),
            "roll_span_sec": float(roll_span),
            "buffer_pose_cap": int(self._buffer_pose_cap),
            "min_pose_count": 5,
        }
        if len(entries) < info["min_pose_count"]:
            info["reason"] = (
                f"no_window: poses {len(entries)} < {info['min_pose_count']} "
                f"in last {duration:.2f}s"
            )
            return None, info
        return np.stack([pose for _, pose in entries], axis=0), info

    def _duration_for_move(self, move: ChartMove) -> float:
        table = self.move_library.moves.get(move.move_name)
        duration_beats = self._duration_beats_for_move(move)
        if duration_beats > 0.0 and self.chart.bpm > 0.0:
            return max(5.0 / 30.0, duration_beats * 60.0 / float(self.chart.bpm))
        if table is not None:
            return self._duration_for_table(table)
        return self.move_library.target_len / 30.0

    def _duration_beats_for_move(self, move: ChartMove) -> float:
        table = self.move_library.moves.get(move.move_name)
        duration_beats = float(move.duration_beats or 0.0)
        if duration_beats <= 0.0 and table is not None:
            duration_beats = float(table.duration_beats)
        return max(0.0, duration_beats)

    def _duration_for_table(self, table) -> float:
        if table.duration_beats > 0.0 and self.chart.bpm > 0.0:
            return max(5.0 / 30.0, table.duration_beats * 60.0 / float(self.chart.bpm))
        return float(table.duration_sec)

    def _scoring_time(self, play_time_sec: float) -> float:
        return float(play_time_sec) - self.input_latency_sec

    def _update_scoring(self, now: float) -> None:
        """Evaluate throughout each hit window and register its best score once."""
        next_pending = []
        focus_debug = None
        terminal_snapshots = []
        for idx in self._pending:
            move = self.chart.moves[idx]
            window_start = move.beat_sec - move.scoring_window_sec
            window_end = move.beat_sec + move.scoring_window_sec
            if now < window_start:
                next_pending.append(idx)
                if focus_debug is None:
                    focus_debug = self._debug_snapshot(
                        now, idx, move, phase="waiting"
                    )
                continue

            if now <= window_end:
                next_pending.append(idx)
                window, window_info = self._window_for_move_with_info(now, move)
                self._last_window_info[idx] = window_info
                focus_debug = self._debug_snapshot(
                    now,
                    idx,
                    move,
                    phase="active",
                    window_info=window_info,
                    score=self._best_scores.get(idx),
                    reason=window_info.get("reason", ""),
                )
                last_evaluated = self._last_evaluated.get(idx)
                if last_evaluated is not None and now - last_evaluated < 0.1:
                    continue
                if window is None:
                    continue
                score = self.score_engine.score_move(window, now, move)
                score.debug_reason = self._miss_reason(score)
                self._last_evaluated[idx] = now
                self._last_frame_score = score
                previous = self._best_scores.get(idx)
                if previous is None or score.total > previous.total:
                    self._best_scores[idx] = score
                focus_debug = self._debug_snapshot(
                    now,
                    idx,
                    move,
                    phase="active",
                    window_info=window_info,
                    score=self._best_scores.get(idx),
                    reason=score.debug_reason,
                )
                continue

            best = self._best_scores.pop(idx, None)
            if best is None:
                window_info = self._last_window_info.get(idx, {})
                reason = window_info.get("reason", "no_eval: scoring window passed without a valid pose window")
                best = FrameScore(
                    similarity=0.0,
                    beat_error_sec=move.scoring_window_sec,
                    beat_score=0.0,
                    trajectory_score=0.0,
                    total=0.0,
                    action=move.move_name,
                    played_time_sec=now,
                    debug_reason=reason,
                )
            else:
                best.debug_reason = self._miss_reason(best)
            self._last_frame_score = best
            self.stats.register(best, threshold=self.pass_threshold)
            self._last_judgement_info = self._debug_snapshot(
                now,
                idx,
                move,
                phase="judged",
                window_info=self._last_window_info.get(idx, {}),
                score=best,
                reason=best.debug_reason,
            )
            focus_debug = self._last_judgement_info
            terminal_snapshots.append(self._last_judgement_info)
            self._last_evaluated.pop(idx, None)
            self._last_window_info.pop(idx, None)
        self._pending = next_pending
        if focus_debug is None and self._last_judgement_info:
            focus_debug = self._last_judgement_info
        self._debug_lines = self._format_debug_lines(now, focus_debug)
        if self.debug_terminal:
            for snapshot in terminal_snapshots:
                self._print_debug_snapshot(now, snapshot)

    def _debug_snapshot(
        self,
        now: float,
        idx: int,
        move: ChartMove,
        phase: str,
        window_info: Optional[dict] = None,
        score: Optional[FrameScore] = None,
        reason: str = "",
    ) -> dict:
        duration = self._duration_for_move(move)
        duration_beats = self._duration_beats_for_move(move)
        info = dict(window_info or {})
        return {
            "idx": idx,
            "total": len(self.chart.moves),
            "phase": phase,
            "move": move,
            "dt_sec": float(now - move.beat_sec),
            "window_start": float(move.beat_sec - move.scoring_window_sec),
            "window_end": float(move.beat_sec + move.scoring_window_sec),
            "duration_sec": float(info.get("duration_sec", duration)),
            "duration_beats": float(info.get("duration_beats", duration_beats)),
            "window_info": info,
            "score": score,
            "reason": reason,
        }

    def _miss_reason(self, score: FrameScore) -> str:
        if score.total >= self.pass_threshold:
            return "hit"
        if not score.detected_action and score.similarity <= 0.0:
            return "no_score: expected move missing or no embedding"
        if score.beat_score < 0.35:
            return "timing_low: camera/audio/action timing is off"
        if score.similarity < 0.45:
            return "similarity_low: pose window does not match expected action"
        if (
            score.detected_action
            and score.detected_action != score.action
            and score.detected_similarity > score.similarity
        ):
            return f"action_confused: detected {score.detected_action}"
        if score.trajectory_available and score.trajectory_score < 0.35:
            return "trajectory_low: motion direction differs"
        return "total_low: combined score below pass threshold"

    def _format_debug_lines(self, now: float, snapshot: Optional[dict]) -> List[str]:
        lines = [
            f"score_t={now:6.2f}s pass={self.pass_threshold:.2f} "
            f"input_latency={self.input_latency_sec:+.2f}s"
        ]
        if snapshot is None:
            lines.append("debug: no pending move")
            return lines

        move: ChartMove = snapshot["move"]
        score: Optional[FrameScore] = snapshot.get("score")
        info = snapshot.get("window_info") or {}
        phase = snapshot["phase"]
        lines.append(
            f"{phase} #{snapshot['idx'] + 1}/{snapshot['total']} {move.move_name} "
            f"beat={move.beat_index} @{move.beat_sec:.2f}s dt={snapshot['dt_sec']:+.2f}s "
            f"hitwin=[{snapshot['window_start']:.2f},{snapshot['window_end']:.2f}]"
        )
        lines.append(
            f"action_win={snapshot['duration_sec']:.2f}s/{snapshot['duration_beats']:.2f}b "
            f"poses={info.get('window_pose_count', 0)}/{info.get('min_pose_count', 5)} "
            f"span={info.get('window_span_sec', 0.0):.2f}s "
            f"roll={info.get('roll_pose_count', len(self._roll))}/{self._buffer_pose_cap} "
            f"rollspan={info.get('roll_span_sec', 0.0):.2f}s"
        )
        if score is not None:
            detected = score.detected_action or "unknown"
            best_dt = score.played_time_sec - move.beat_sec
            mirror_state = "off"
            if score.mirror_enabled:
                mirror_state = "yes" if score.matched_mirror else "no"
            lines.append(
                f"best total={score.total:.3f} sim={score.similarity:.3f} "
                f"traj={score.trajectory_score:.3f} poseQ={score.pose_quality:.3f} "
                f"gate={score.timing_gate:.3f} beat={score.beat_score:.3f} "
                f"err={score.beat_error_sec:.3f}s best_dt={best_dt:+.3f}s "
                f"mirror={mirror_state}"
            )
            lines.append(
                f"detected={detected} detSim={score.detected_similarity:.3f} "
                f"reason={snapshot.get('reason') or score.debug_reason or 'ok'}"
            )
        else:
            lines.append(f"reason={snapshot.get('reason') or 'waiting for scoring window'}")
        return lines[:5]

    def _print_debug_snapshot(self, now: float, snapshot: Optional[dict]) -> None:
        if snapshot is None:
            return
        lines = self._format_debug_lines(now, snapshot)
        if not lines:
            return
        print("[debug] " + lines[0], flush=True)
        for line in lines[1:]:
            print("        " + line, flush=True)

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
        tail_sec = max(0.0, self.input_latency_sec) + self._max_scoring_window_sec
        return now >= max(0.0, duration + tail_sec - 0.02)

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
        hud_height = 105 + (18 * len(self._debug_lines) if self.debug_hud else 0)
        cv2.rectangle(frame, (0, 0), (w, min(h, hud_height)), (0, 0, 0), -1)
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
                             f"total={fs.total:.2f} sim={fs.similarity:.2f} "
                             f"traj={fs.trajectory_score:.2f} beat={fs.beat_score:.2f}",
                        (10, 100), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1, cv2.LINE_AA)
        if self.debug_hud:
            for i, line in enumerate(self._debug_lines):
                cv2.putText(
                    frame,
                    line[:150],
                    (10, 125 + 18 * i),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.42,
                    (210, 210, 210),
                    1,
                    cv2.LINE_AA,
                )

        # Upcoming move preview.
        next_moves = [
            (i, mv) for i, mv in enumerate(self.chart.moves)
            if mv.beat_sec >= now and mv.move_name in self.move_library.moves
        ][:3]
        if next_moves:
            preview_y = 130 + (18 * len(self._debug_lines) if self.debug_hud else 0)
            for k, (i, mv) in enumerate(next_moves):
                color = (0, 200, 255) if k == 0 else (120, 120, 120)
                cv2.putText(frame, f"{mv.move_name} @ {_frame_to_timecode(mv.beat_sec)}",
                            (10, preview_y + 25 * k), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                            color, 1, cv2.LINE_AA)


def _frame_to_timecode(seconds: float) -> str:
    m = int(seconds // 60)
    s = int(seconds % 60)
    return f"{m:02d}:{s:02d}"
