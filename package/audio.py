"""Audio analysis: BPM detection + beat/onset extraction for dance charts.

Built on top of librosa's tempo/onset utilities. The output is a small
:class:`BeatGrid` (constant BPM, beat timestamps) plus a sorted list of onset
times for sections where the BPM grid is too sparse (instrumentals, free
sections). All times in seconds. A BPM multiplier can convert the detected
song tempo into the effective chart/play tempo. When a beat offset is provided,
the beat grid uses a deterministic ``offset + n * 60 / bpm`` timeline.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional, Tuple

import numpy as np
import librosa


@dataclass
class BeatGrid:
    """Constant-BPM beat grid for an entire song.

    Attributes
    ----------
    bpm : float
        Estimated tempo (beats per minute).
    beat_times_sec : np.ndarray
        Beat timestamps (seconds) computed on the analyzed audio.
    duration_sec : float
        Total song duration in seconds.
    """

    bpm: float
    beat_times_sec: np.ndarray
    duration_sec: float

    # --- Convenience helpers -------------------------------------------------

    def beats_between(self, t_start: float, t_end: float) -> np.ndarray:
        return self.beat_times_sec[(self.beat_times_sec >= t_start) & (self.beat_times_sec <= t_end)]

    def nearest_beat(self, t: float) -> float:
        if self.beat_times_sec.size == 0:
            return t
        idx = int(np.argmin(np.abs(self.beat_times_sec - t)))
        return float(self.beat_times_sec[idx])

    def measure_idx(self, t: float, beats_per_measure: int = 4) -> int:
        """Return the measure index that contains time ``t``."""
        if self.beat_times_sec.size == 0:
            return 0
        idx = int(np.argmin(np.abs(self.beat_times_sec - t)))
        return idx // max(1, beats_per_measure)

    def time_of_beat(self, beat_index: int) -> float:
        if 0 <= beat_index < len(self.beat_times_sec):
            return float(self.beat_times_sec[beat_index])
        # Extrapolate from the last beat via the per-beat duration.
        if self.bpm <= 0 or self.beat_times_sec.size == 0:
            return float(beat_index)
        if beat_index >= len(self.beat_times_sec):
            last_idx = len(self.beat_times_sec) - 1
            n = beat_index - last_idx
            per_beat = 60.0 / self.bpm
            return float(self.beat_times_sec[last_idx] + n * per_beat)
        # Otherwise extrapolate backwards from time 0.
        per_beat = 60.0 / self.bpm
        return float(beat_index * per_beat)

    def to_dict(self) -> dict:
        return {
            "bpm": float(self.bpm),
            "beat_times_sec": self.beat_times_sec.tolist(),
            "duration_sec": float(self.duration_sec),
        }

    @classmethod
    def from_dict(cls, d: dict) -> "BeatGrid":
        return cls(
            bpm=float(d["bpm"]),
            beat_times_sec=np.asarray(d["beat_times_sec"], dtype=np.float64),
            duration_sec=float(d["duration_sec"]),
        )


def analyze_song(
    audio_path: str,
    sr: int = 22050,
    max_bpm: float = 250.0,
    min_bpm: float = 60.0,
    beat_offset_sec: Optional[float] = None,
    bpm_multiplier: float = 1.0,
) -> Tuple[BeatGrid, np.ndarray]:
    """Analyze an audio file and return (BeatGrid, onsets_sec).

    Parameters
    ----------
    audio_path : str
        Path to MP3/WAV/etc.
    sr : int
        Sample rate used by librosa.
    max_bpm, min_bpm : float
        Target tempo range. ``librosa.beat.beat_track`` does not accept
        these directly; instead we use ``start_bpm`` as an initial guess for
        the estimator and clamp the resulting tempo into ``[min_bpm, max_bpm]``
        after the call (halving/doubling as needed) to keep the contract
        stable.
    beat_offset_sec : float, optional
        If provided, generate beat times from ``offset + n * 60 / bpm`` using
        the effective BPM instead of librosa's per-beat timestamps.
    bpm_multiplier : float
        Multiply the detected BPM before building the chart beat grid. For
        example, ``2.0`` creates a double-time chart and ``0.5`` creates a
        half-time chart.

    Returns
    -------
    beat_grid : BeatGrid
    onsets_sec : np.ndarray, shape (n,)
        Onset envelope-peak times for sections where beats are too sparse.
    """
    y, sr_loaded = librosa.load(audio_path, sr=sr, mono=True)
    duration = float(len(y) / sr_loaded)

    # Tempo + beats. librosa.beat.beat_track uses start_bpm as an initial guess
    # (no min_tempo/max_tempo kwargs); we snap the result into [min, max]
    # using octave halving/doubling.
    tempo, beat_frames = librosa.beat.beat_track(
        y=y, sr=sr_loaded, units="frames",
        start_bpm=max(min_bpm, min(max_bpm, 120.0)),
    )
    if isinstance(tempo, np.ndarray):
        tempo = float(tempo[0])
    else:
        tempo = float(tempo)
    # Snap tempo into the requested range by halving/doubling.
    while tempo > 0 and tempo > max_bpm:
        tempo /= 2.0
    while tempo > 0 and tempo < min_bpm:
        tempo *= 2.0
    bpm_multiplier = float(bpm_multiplier)
    if bpm_multiplier <= 0:
        raise ValueError("bpm_multiplier must be greater than 0")

    raw_beat_times = librosa.frames_to_time(beat_frames, sr=sr_loaded)
    effective_tempo = tempo * bpm_multiplier
    if beat_offset_sec is None and abs(bpm_multiplier - 1.0) <= 1e-9:
        beat_times = raw_beat_times
    else:
        offset = (
            float(beat_offset_sec)
            if beat_offset_sec is not None
            else float(raw_beat_times[0]) if raw_beat_times.size else 0.0
        )
        beat_times = regular_beat_times(
            bpm=effective_tempo,
            offset_sec=offset,
            duration_sec=duration,
        )

    # Onset envelope peak times (used by the auto-choreographer to find
    # energetic sections even when the beat grid is steady).
    onset_env = librosa.onset.onset_strength(y=y, sr=sr_loaded)
    onset_frames = librosa.util.peak_pick(onset_env, pre_max=3, post_max=3,
                                           pre_avg=5, post_avg=5,
                                           delta=0.5, wait=10)
    onset_times = librosa.frames_to_time(onset_frames, sr=sr_loaded)

    grid = BeatGrid(bpm=effective_tempo, beat_times_sec=beat_times.astype(np.float64),
                    duration_sec=duration)
    return grid, onset_times.astype(np.float64)


def regular_beat_times(bpm: float, offset_sec: float, duration_sec: float) -> np.ndarray:
    """Generate a regular beat timeline: offset + n * 60 / bpm.

    ``offset_sec`` is the time of beat index 0. The generated grid only uses
    n >= 0, so positive offsets do not create earlier negative-index beats.
    Beats outside [0, duration_sec] are excluded, so negative offsets are still
    supported while the persisted grid remains inside the song timeline.
    """
    bpm = float(bpm)
    if bpm <= 0:
        return np.empty((0,), dtype=np.float64)
    interval = 60.0 / bpm
    start_n = max(0, int(np.ceil((0.0 - float(offset_sec)) / interval)))
    end_n = int(np.floor((float(duration_sec) - float(offset_sec)) / interval))
    if end_n < start_n:
        return np.empty((0,), dtype=np.float64)
    indices = np.arange(start_n, end_n + 1, dtype=np.float64)
    return (float(offset_sec) + indices * interval).astype(np.float64)


def load_beat_grid_from_dict(d: dict) -> BeatGrid:
    return BeatGrid.from_dict(d)
