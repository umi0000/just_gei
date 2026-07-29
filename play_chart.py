"""Play a dance game: webcam + chart audio -> realtime scoring + OpenCV UI.

Usage
-----
    python play_chart.py --chart data/charts/song.chart.json \\
        --move-library data/ref_moves --cam 0

The chart references an audio_path; when available, it is played directly and
the audio clock drives chart timing. Press ``Space`` to pause/resume, ``q`` or
``Esc`` to exit.
"""

from __future__ import annotations

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from package.chart import load_chart
from package.audio_playback import list_output_devices
from package.move_tables import load_move_library
from package.runtime import GameRuntime


def main() -> None:
    parser = argparse.ArgumentParser(description="Play/live-score a chart with webcam.")
    parser.add_argument("--chart", help="Path to the chart .json file.")
    parser.add_argument("--move-library",
                        help="Directory with trained MoveTable .npz files.")
    parser.add_argument("--cam", type=int, default=0, help="Webcam index (0 default).")
    parser.add_argument("--window-frames", type=int, default=60)
    parser.add_argument("--pass-threshold", type=float, default=0.5)
    parser.add_argument(
        "--embed-dim", type=int, default=None,
        help="Optional compatibility check; the library manifest is authoritative.",
    )
    parser.add_argument(
        "--in-channels", type=int, default=None, choices=[2, 3],
        help="Optional compatibility check; the library manifest is authoritative.",
    )
    parser.add_argument("--model-seed", type=int, default=None)
    parser.add_argument("--max-seconds", type=float, default=None,
                        help="Stop loop after this many seconds (debugging).")
    parser.add_argument("--no-audio", action="store_true",
                        help="Disable built-in chart audio playback.")
    parser.add_argument("--audio-volume", type=float, default=1.0,
                        help="Audio playback volume multiplier (default 1.0).")
    parser.add_argument("--audio-device", default=None,
                        help="Output device index or name substring for sounddevice.")
    parser.add_argument("--list-audio-devices", action="store_true",
                        help="List available output audio devices and exit.")
    parser.add_argument(
        "--debug-hud",
        action="store_true",
        help="Show detailed scoring diagnostics on the camera window.",
    )
    parser.add_argument(
        "--debug-terminal",
        action="store_true",
        help="Print scoring diagnostics to stdout once after each judged move.",
    )
    parser.add_argument(
        "--input-latency-sec",
        type=float,
        default=0.0,
        help="Shift scoring time for delayed camera/OBS input. Positive values "
             "mean the camera feed lags behind the chart audio.",
    )
    parser.add_argument(
        "--mirror",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Allow mirrored pose matching during play. Use --no-mirror when the "
             "camera/OBS feed already has the same left-right orientation as training.",
    )
    args = parser.parse_args()

    if args.list_audio_devices:
        print("Output audio devices:")
        for line in list_output_devices():
            print("  " + line)
        return

    if not args.chart:
        parser.error("--chart is required unless --list-audio-devices is used")
    if not args.move_library:
        parser.error("--move-library is required unless --list-audio-devices is used")

    print("Loading chart:", args.chart)
    chart = load_chart(args.chart)
    print(f"  title='{chart.title}'  bpm={chart.bpm:.1f}  "
          f"moves={len(chart.moves)}")

    print("Loading move library:", args.move_library)
    lib = load_move_library(args.move_library)
    if not lib.moves:
        parser.error("Move library is empty; no chart action can be scored.")
    print("   moves:", lib.list_moves())

    checks = {
        "embed_dim": args.embed_dim,
        "in_channels": args.in_channels,
        "model_seed": args.model_seed,
    }
    mismatches = [
        f"{key}={value} (library has {getattr(lib, key)})"
        for key, value in checks.items()
        if value is not None and value != getattr(lib, key)
    ]
    if mismatches:
        parser.error("Runtime options do not match the move library: " + ", ".join(mismatches))
    try:
        model = lib.create_model()
    except ValueError as exc:
        parser.error(str(exc))

    missing = sorted({move.move_name for move in chart.moves} - set(lib.moves))
    if missing:
        print(
            "  WARNING: chart actions missing from the library:", ", ".join(missing),
            "(these entries will always miss)",
        )

    print(f"Mirror matching: {'on' if args.mirror else 'off'}")
    print("Starting runtime... press q/Esc to quit.")
    runtime = GameRuntime(chart=chart, move_library=lib, model=model,
                          cam_index=args.cam, window_frames=args.window_frames,
                          pass_threshold=args.pass_threshold,
                          visualize=True,
                          audio_enabled=not args.no_audio,
                          audio_volume=args.audio_volume,
                          audio_device=args.audio_device,
                          debug_hud=args.debug_hud,
                          debug_terminal=args.debug_terminal,
                          input_latency_sec=args.input_latency_sec,
                          mirror_enabled=args.mirror)
    stats = runtime.run(max_seconds=args.max_seconds)

    pv = (stats.n_hit / max(1, stats.n_hit + stats.n_miss)) * 100.0
    print()
    print(f"Final score: {int(stats.score)}")
    print(f"Hit/Total: {stats.n_hit}/{stats.n_hit + stats.n_miss}  ({pv:.1f}%)")
    print(f"Best combo: {stats.best_combo}")


if __name__ == "__main__":
    main()
