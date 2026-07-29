"""Chart schema: the dance choreography that the game plays against.

A Chart combines:
  * a reference to an audio file (the song)
  * the audio BeatGrid (BPM + beat timestamps)
  * a list of :class:`ChartMove` entries, each one anchored to a beat time and
    carrying a reference to a move name (looked up in the MoveLibrary at
    runtime) plus an optional fixed *reference embedding* drift
    (single-prototype user's per-chart tuning),
  * a list of :class:`ScoringWindow`s: `[t_start, t_end]` ranges that define
    when scoring is active. Windows of length 0 (single beat) mean the player
    must hit the move exactly at that beat.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional

import numpy as np

from .audio import BeatGrid


@dataclass
class ChartMove:
    """A single choreographed move with its target beat.

    Attributes
    ----------
    move_name : str
        Name of the reference move (must be present in MoveLibrary).
    beat_sec : float
        Target hit time, in seconds.
    beat_index : int
        Index of the beat this move is aligned to in the BeatGrid.
    scoring_window_sec : float
        Half-width of the tolerance window (e.g., 0.5s default). The scoring
        window is ``[beat_sec - scoring_window_sec, beat_sec + scoring_window_sec]``.
    duration_beats : float
        Length of the action phrase in beats. When present, runtime uses the
        current chart BPM/beat grid to derive the action window duration.
    intensity : float
        Rough amplitude / scale of the move in [0,1]. Higher = more energetic.
    label : str
        Display label on the track.
    """

    move_name: str
    beat_sec: float
    beat_index: int
    scoring_window_sec: float = 0.5
    duration_beats: float = 0.0
    intensity: float = 0.6
    label: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "ChartMove":
        return cls(
            move_name=str(d["move_name"]),
            beat_sec=float(d["beat_sec"]),
            beat_index=int(d["beat_index"]),
            scoring_window_sec=float(d.get("scoring_window_sec", 0.5)),
            duration_beats=float(d.get("duration_beats", 0.0)),
            intensity=float(d.get("intensity", 0.6)),
            label=str(d.get("label", "")),
        )


@dataclass
class ScoringWindow:
    """A range of beats over which the player is being scored."""

    start_sec: float
    end_sec: float
    label: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "ScoringWindow":
        return cls(
            start_sec=float(d["start_sec"]),
            end_sec=float(d["end_sec"]),
            label=str(d.get("label", "")),
        )


@dataclass
class Chart():
    """The full choreography for a song."""

    title: str
    artist: str = ""
    audio_path: str = ""
    chart_path: str = ""
    bpm: float = 120.0
    duration_sec: float = 0.0
    moves: List[ChartMove] = field(default_factory=list)
    scoring_windows: List[ScoringWindow] = field(default_factory=list)
    beat_grid: Optional[Dict[str, Any]] = None

    # --- Convenience ---------------------------------------------------------

    @property
    def move_times(self) -> np.ndarray:
        return np.asarray([m.beat_sec for m in self.moves], dtype=np.float64)

    def beat_grid_obj(self) -> Optional[BeatGrid]:
        if self.beat_grid is None:
            return None
        return BeatGrid.from_dict(self.beat_grid)

    def moves_in_window(self, t_start: float, t_end: float) -> List[ChartMove]:
        return [m for m in self.moves if t_start - 1e-6 <= m.beat_sec <= t_end + 1e-6]

    # --- Serialization -------------------------------------------------------

    def to_dict(self) -> Dict[str, Any]:
        return {
            "format": "just_dance_like.chart.v1",
            "title": self.title,
            "artist": self.artist,
            "audio_path": self.audio_path,
            "chart_path": self.chart_path,
            "bpm": float(self.bpm),
            "duration_sec": float(self.duration_sec),
            "moves": [m.to_dict() for m in self.moves],
            "scoring_windows": [w.to_dict() for w in self.scoring_windows],
            "beat_grid": self.beat_grid,
        }

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "Chart":
        return cls(
            title=str(d.get("title", "")),
            artist=str(d.get("artist", "")),
            audio_path=str(d.get("audio_path", "")),
            chart_path=str(d.get("chart_path", "")),
            bpm=float(d.get("bpm", 120.0)),
            duration_sec=float(d.get("duration_sec", 0.0)),
            moves=[ChartMove.from_dict(m) for m in d.get("moves", [])],
            scoring_windows=[ScoringWindow.from_dict(w) for w in d.get("scoring_windows", [])],
            beat_grid=d.get("beat_grid"),
        )


def save_chart(chart: Chart, path: str) -> None:
    """Save a Chart to JSON."""
    import json
    with open(path, "w", encoding="utf-8") as f:
        json.dump(chart.to_dict(), f, indent=2, ensure_ascii=False)


def load_chart(path: str) -> Chart:
    """Load a Chart from JSON."""
    import json
    with open(path, "r", encoding="utf-8") as f:
        d = json.load(f)
    chart = Chart.from_dict(d)
    if not chart.chart_path:
        chart.chart_path = path
    return chart
