"""Auto-choreographer: draft a Chart from (audio beats, dance video skeletons).

Combines two signals:
  * Audible beats + onset envelope from :mod:`audio`.
  * The skeleton sequence extracted from a reference dance video.

With a move library, the video is scanned using each trained action's duration,
matches below that action's calibrated threshold are rejected, duplicate
detections are suppressed, and retained actions are snapped to the beat grid.
Without a library, the legacy energy-based ``reference`` draft mode remains
available for manual authoring.
"""

from __future__ import annotations

from typing import List, Optional, Tuple

import numpy as np

from .audio import BeatGrid
from .chart import Chart, ChartMove, ScoringWindow
from .lib.dataset import mirror_preprocessed_sequence, preprocess_for_model
from .lib.protogcn_model import ProtoGCN
from .lib.skeleton_extractor import SkeletonExtractor
from .move_tables import MoveLibrary


class AutoChoreographer:
    """Build a draft :class:`Chart` from audio + a reference dance video."""

    def __init__(
        self,
        beat_grid: BeatGrid,
        song_audio_path: str,
        song_title: str = "",
        song_artist: str = "",
    ) -> None:
        self.beat_grid = beat_grid
        self.song_audio_path = song_audio_path
        self.song_title = song_title
        self.song_artist = song_artist

    def choreograph_from_reference(
        self,
        reference_video_path: Optional[str] = None,
        precomputed_skeleton: Optional[Tuple[np.ndarray, float]] = None,
        move_pairs: Optional[List[Tuple[float, str]]] = None,  # (beat_sec, move_name) overrides
        min_energy_quantile: float = 0.55,
        scoring_window_sec: float = 0.5,
        move_name_default: str = "reference",
        exclude_intro_sec: float = 4.0,
        exclude_outro_sec: float = 4.0,
        use_downbeats_only: bool = True,
        move_library: Optional[MoveLibrary] = None,
        model: Optional[ProtoGCN] = None,
        detection_hop_sec: float = 0.10,
        detection_threshold: Optional[float] = None,
        detection_cooldown_sec: Optional[float] = None,
    ) -> Chart:
        """Build the draft chart.

        Parameters
        ----------
        reference_video_path : str
            Path to a demo dance video. Required if ``precomputed_skeleton`` is None.
        precomputed_skeleton : optional tuple (skeleton, fps)
            Pre-extracted (T, V, C) skeleton sequence + fps.
        move_pairs : optional list of (beat_sec, move_name)
            If provided, manually anchor specific beats to move names.
        min_energy_quantile : float
            Beats whose local frame energy is below this quantile are skipped.
        scoring_window_sec, exclude_intro_sec, exclude_outro_sec, use_downbeats_only :
            Tuning knobs for the candidate selection.
        move_name_default : str
            Move name assigned to beats that have no manual override and no
            matching MoveTable entry.

        Returns
        -------
        Chart
        """
        if precomputed_skeleton is None:
            if reference_video_path is None:
                raise ValueError("Either reference_video_path or precomputed_skeleton must be given.")
            with SkeletonExtractor() as extractor:
                skeleton, fps = extractor.extract_from_video(reference_video_path)
        else:
            skeleton, fps = precomputed_skeleton

        if move_library is not None and move_library.moves:
            model = model or move_library.create_model()
            moves = self._detect_trained_moves(
                skeleton=skeleton,
                fps=fps,
                move_library=move_library,
                model=model,
                scoring_window_sec=scoring_window_sec,
                exclude_intro_sec=exclude_intro_sec,
                exclude_outro_sec=exclude_outro_sec,
                use_downbeats_only=use_downbeats_only,
                detection_hop_sec=detection_hop_sec,
                detection_threshold=detection_threshold,
                detection_cooldown_sec=detection_cooldown_sec,
            )
            for anchor_time, anchor_name in move_pairs or []:
                nearest = next(
                    (move for move in moves if abs(move.beat_sec - anchor_time) < 1e-3),
                    None,
                )
                if nearest is not None:
                    nearest.move_name = anchor_name
                else:
                    beat_index = int(
                        np.argmin(np.abs(self.beat_grid.beat_times_sec - anchor_time))
                    )
                    moves.append(
                        ChartMove(
                            move_name=anchor_name,
                            beat_sec=float(anchor_time),
                            beat_index=beat_index,
                            scoring_window_sec=scoring_window_sec,
                            intensity=1.0,
                        )
                    )
            moves.sort(key=lambda move: move.beat_sec)
            windows = [
                ScoringWindow(
                    start_sec=move.beat_sec - move.scoring_window_sec,
                    end_sec=move.beat_sec + move.scoring_window_sec,
                    label=move.move_name,
                )
                for move in moves
            ]
            return self._build_chart(moves, windows)

        beat_times = self.beat_grid.beat_times_sec
        if use_downbeats_only:
            beat_times = beat_times[::4] if len(beat_times) > 4 else beat_times[:0]
            # If the song is very short we may have dropped to zero beats;
            # fall back to all beats.
            if len(beat_times) == 0:
                beat_times = self.beat_grid.beat_times_sec

        # Local energy around each beat: sum of |Δx|+|Δy| over joints in window.
        energies = np.zeros(len(beat_times), dtype=np.float32)
        slide_window_sec = 1.0
        for i, bt in enumerate(beat_times):
            t_start = max(0.0, bt - slide_window_sec / 2)
            t_end = bt + slide_window_sec / 2
            i0 = int(t_start * fps)
            i1 = int(t_end * fps)
            if i1 - i0 < 2:
                continue
            window = skeleton[i0:i1, :, :2].astype(np.float32)
            # displacement energy = mean(|Δ|)
            energy = np.mean(np.abs(np.diff(window, axis=0))) if window.shape[0] >= 2 else 0.0
            energies[i] = float(energy)

        # Build either a fixed candidate list or threshold-based selection.
        candidates: List[Tuple[float, int]] = []
        non_zero = energies[energies > 0]
        if non_zero.size == 0:
            threshold = 0.0
        else:
            threshold = float(np.quantile(non_zero, min_energy_quantile))
        for i, (bt, e) in enumerate(zip(beat_times, energies)):
            if bt < exclude_intro_sec or bt > self.beat_grid.duration_sec - exclude_outro_sec:
                continue
            if e >= threshold:
                candidates.append((float(bt), i))

        moves: List[ChartMove] = []
        windows: List[ScoringWindow] = []
        override = {t: name for (t, name) in (move_pairs or [])}
        for bt, idx in candidates:
            move_name = override.get(round(bt, 3), move_name_default)
            beat_index = int(round(bt * self.beat_grid.bpm / 60.0))
            scoring_window = ScoringWindow(start_sec=bt - scoring_window_sec,
                                             end_sec=bt + scoring_window_sec,
                                             label="move")
            windows.append(scoring_window)
            moves.append(ChartMove(move_name=move_name,
                                    beat_sec=bt,
                                    beat_index=beat_index,
                                    scoring_window_sec=scoring_window_sec,
                                    intensity=float(min(1.0, 0.4 + 0.6 * energies[idx]))))

        # Sort by beat_sec.
        moves.sort(key=lambda m: m.beat_sec)
        windows.sort(key=lambda w: w.start_sec)

        return self._build_chart(moves, windows)

    def _build_chart(
        self,
        moves: List[ChartMove],
        windows: List[ScoringWindow],
    ) -> Chart:
        return Chart(
            title=self.song_title or "",
            artist=self.song_artist or "",
            audio_path=self.song_audio_path,
            chart_path="",  # filled by save_chart
            bpm=float(self.beat_grid.bpm),
            duration_sec=float(self.beat_grid.duration_sec),
            moves=moves,
            scoring_windows=windows,
            beat_grid=self.beat_grid.to_dict(),
        )

    def _detect_trained_moves(
        self,
        skeleton: np.ndarray,
        fps: float,
        move_library: MoveLibrary,
        model: ProtoGCN,
        scoring_window_sec: float,
        exclude_intro_sec: float,
        exclude_outro_sec: float,
        use_downbeats_only: bool,
        detection_hop_sec: float,
        detection_threshold: Optional[float],
        detection_cooldown_sec: Optional[float],
    ) -> List[ChartMove]:
        """Find trained action occurrences, suppress duplicates, then snap to beats."""
        move_library.validate_model(model)
        candidates = []
        video_duration = len(skeleton) / max(float(fps), 1e-6)
        hop_frames = max(1, int(round(max(detection_hop_sec, 0.01) * fps)))

        for name, move in move_library.moves.items():
            window_frames = max(5, int(round(move.duration_sec * fps)))
            samples = []
            end_times = []
            for end_frame in range(window_frames, len(skeleton) + 1, hop_frames):
                end_time = end_frame / max(float(fps), 1e-6)
                if end_time < exclude_intro_sec:
                    continue
                if end_time > video_duration - exclude_outro_sec:
                    continue
                sample = preprocess_for_model(
                    skeleton[end_frame - window_frames:end_frame],
                    target_len=move_library.target_len,
                    in_channels=move_library.in_channels,
                )
                samples.extend([sample, mirror_preprocessed_sequence(sample)])
                end_times.append(end_time)
            if not samples:
                continue
            embeddings = model.embed(np.stack(samples, axis=0))
            threshold = (
                move.match_threshold
                if detection_threshold is None
                else float(detection_threshold)
            )
            for index, end_time in enumerate(end_times):
                score = move.best_similarity(embeddings[index * 2:index * 2 + 2])
                if score >= threshold:
                    candidates.append(
                        {
                            "name": name,
                            "score": score,
                            "time": end_time,
                            "duration": move.duration_sec,
                        }
                    )

        # Highest-confidence candidate wins locally, both against duplicate
        # windows for one action and competing action labels at the same time.
        kept = []
        for candidate in sorted(candidates, key=lambda item: item["score"], reverse=True):
            cooldown = (
                float(detection_cooldown_sec)
                if detection_cooldown_sec is not None
                else max(0.75, float(candidate["duration"]))
            )
            if any(abs(candidate["time"] - other["time"]) < cooldown for other in kept):
                continue
            kept.append(candidate)

        all_beats = self.beat_grid.beat_times_sec
        if all_beats.size == 0:
            return []
        allowed_indices = np.arange(len(all_beats), dtype=int)
        if use_downbeats_only and len(allowed_indices) > 4:
            allowed_indices = allowed_indices[::4]
        allowed_beats = all_beats[allowed_indices]

        by_beat = {}
        for candidate in sorted(kept, key=lambda item: item["score"], reverse=True):
            allowed_position = int(np.argmin(np.abs(allowed_beats - candidate["time"])))
            beat_index = int(allowed_indices[allowed_position])
            beat_sec = float(all_beats[beat_index])
            if beat_index in by_beat:
                continue
            by_beat[beat_index] = ChartMove(
                move_name=str(candidate["name"]),
                beat_sec=beat_sec,
                beat_index=beat_index,
                scoring_window_sec=scoring_window_sec,
                intensity=float(np.clip(candidate["score"], 0.0, 1.0)),
                label=f"match={candidate['score']:.3f}",
            )
        return sorted(by_beat.values(), key=lambda move: move.beat_sec)

    @staticmethod
    def _snap_to_beat(t: float, beat_grid: BeatGrid) -> float:
        return beat_grid.nearest_beat(t)
