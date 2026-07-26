"""Just-Dance-Like: a skeleton-based dance rhythm game + chart authoring kit.

Pipeline / module map
---------------------
package/
    lib/                    # reusable building blocks (MediaPipe / ProtoGCN)
        skeleton_extractor  # video -> (T, 33, 3) normalized skeletons
        protogcn_model      # ST-GCN + PrototypeLibrary backbone
        dataset             # normalize / resample skeleton sequences
    audio.py                # librosa-based BPM + beat grid detection
    audio_playback.py       # sounddevice playback + seek/pause helpers
    move_tables.py         # ProtoGCN reference move tables (trainable)
    chart.py                # Chart schema + JSON load/save
    auto_choreographer.py  # draft Chart from (audio beats, dance video poses)
    editor.py              # OpenCV manual editor for Chart refinement
    scoring.py              # similarity + beat error + trajectory consistency
    runtime.py              # webcam pose -> frame-by-frame score / combo / effects
    player_ui.py            # OpenCV playback window for the game runtime

CLI entry points (project root)
    create_chart.py   # walks: extract poses -> beats -> auto chart -> save
    edit_chart.py     # opens the OpenCV editor
    play_chart.py     # opens the OpenCV game runtime with a chart + song mp3
    train_moves.py    # imports a set of reference move videos -> move table
    test_pipeline.py  # MVP end-to-end synthetic sanity test
"""

from .lib.skeleton_extractor import SkeletonExtractor
from .lib.protogcn_model import ProtoGCN, PrototypeLibrary, ActionPrototype
from .lib.dataset import normalize_skeleton, pad_or_sample_sequence, preprocess_for_model
from .audio import analyze_song, BeatGrid
from .audio_playback import AudioPlayer, AudioPlaybackError, list_output_devices, resolve_audio_path
from .chart import Chart, ChartMove, ScoringWindow, load_chart, save_chart
from .move_tables import MoveTable, MoveLibrary, build_move_table_from_reference_sequence
from .auto_choreographer import AutoChoreographer
from .scoring import ScoreEngine, FrameScore
from .runtime import GameRuntime
from .editor import edit_chart

__all__ = [
    "SkeletonExtractor",
    "ProtoGCN",
    "PrototypeLibrary",
    "ActionPrototype",
    "normalize_skeleton",
    "pad_or_sample_sequence",
    "preprocess_for_model",
    "analyze_song",
    "BeatGrid",
    "AudioPlayer",
    "AudioPlaybackError",
    "list_output_devices",
    "resolve_audio_path",
    "Chart",
    "ChartMove",
    "ScoringWindow",
    "load_chart",
    "save_chart",
    "MoveTable",
    "MoveLibrary",
    "build_move_table_from_reference_sequence",
    "AutoChoreographer",
    "ScoreEngine",
    "FrameScore",
    "GameRuntime",
    "edit_chart",
]
__version__ = "0.1.0"
