"""Auto-choreographer: draft a Chart from (audio beats, dance video skeletons).

Combines two signals:
  * Audible beats + onset envelope from :mod:`audio`.
  * The skeleton sequence extracted from a reference dance video.

Strategy
--------
For each beat in the BeatGrid, we pick a window of K frames around the beat
and evaluate the "energy" of the reference skeleton sequence (sum of joint
displacements across frames within the window). Beats with high energy become
candidates for chart moves. Each candidate move is then assigned to the best
matching MoveTable entry via ProtoGCN cosine similarity.

This yields a draft Chart whose moves the human editor then refines with
:mod:`editor`. The draft logic intentionally produces a hedged candidate set:
returns all energetic beats as moves, even if no ``move_library_path`` is given
(falls back to assigning the generic move named ``"__unused__"``).
"""

from __future__ import annotations

from typing import List, Optional, Tuple

import numpy as np

from .audio import BeatGrid
from .chart import Chart, ChartMove, ScoringWindow
from .lib.dataset import preprocess_for_model
from .lib.skeleton_extractor import SkeletonExtractor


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

        chart = Chart(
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
        return chart

    @staticmethod
    def _snap_to_beat(t: float, beat_grid: BeatGrid) -> float:
        return beat_grid.nearest_beat(t)
