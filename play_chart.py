"""Play a dance game: webcam -> realtime ProtoGCN scoring + OpenCV UI.

Usage
-----
    python play_chart.py --chart data/charts/song.chart.json \\
        --move-library data/ref_moves --cam 0

The chart references an audio_path that is loaded for timing (BPM only); audio
playback itself is currently left as a TODO (中生出 a print op line).

Press ``q`` or ``Esc`` to exit.
"""

from __future__ import annotations

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from package.chart import load_chart
from package.lib.protogcn_model import ProtoGCN
from package.move_tables import MoveLibrary, load_move_library
from package.runtime import GameRuntime


def main() -> None:
    parser = argparse.ArgumentParser(description="Play/live-score a chart with webcam.")
    parser.add_argument("--chart", required=True, help="Path to the chart .json file.")
    parser.add_argument("--move-library", required=True,
                        help="Directory with trained MoveTable .npz files.")
    parser.add_argument("--cam", type=int, default=0, help="Webcam index (0 default).")
    parser.add_argument("--window-frames", type=int, default=60)
    parser.add_argument("--pass-threshold", type=float, default=0.5)
    parser.add_argument("--embed-dim", type=int, default=128)
    parser.add_argument("--in-channels", type=int, default=2, choices=[2, 3])
    parser.add_argument("--max-seconds", type=float, default=None,
                        help="Stop loop after this many seconds (debugging).")
    args = parser.parse_args()

    print("Loading chart:", args.chart)
    chart = load_chart(args.chart)
    print(f"  title='{chart.title}'  bpm={chart.bpm:.1f}  "
          f"moves={len(chart.moves)}")

    print("Loading move library:", args.move_library)
    lib = load_move_library(args.move_library)
    if not lib.moves:
        print("  WARNING: move library is empty; scoring will report 0 similarity.")
    print("   moves:", lib.list_moves())

    model = ProtoGCN(in_channels=args.in_channels, embed_dim=args.embed_dim)

    print("Starting runtime... press q/Esc to quit.")
    runtime = GameRuntime(chart=chart, move_library=lib, model=model,
                          cam_index=args.cam, window_frames=args.window_frames,
                          pass_threshold=args.pass_threshold,
                          visualize=True)
    stats = runtime.run(max_seconds=args.max_seconds)

    pv = (stats.n_hit / max(1, stats.n_hit + stats.n_miss)) * 100.0
    print()
    print(f"Final score: {int(stats.score)}")
    print(f"Hit/Total: {stats.n_hit}/{stats.n_hit + stats.n_miss}  ({pv:.1f}%)")
    print(f"Best combo: {stats.best_combo}")


if __name__ == "__main__":
    main()
