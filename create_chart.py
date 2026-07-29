"""Create a draft Chart for a song's MP3 + an example dance video.

Usage
-----
    python create_chart.py \\
        --song song.mp3 --dance demo_dance.mp4 \\
        --move-library data/ref_moves \\
        --out data/charts/song_draft.chart.json

Steps performed:
  1) Analyze the song: BPM + beat grid + onsets.
  2) Extract skeletons from the dance video (cached if already done).
  3) Run AutoChoreographer -> draft Chart.
  4) Save JSON to --out.
"""

from __future__ import annotations

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from package.audio import analyze_song
from package.auto_choreographer import AutoChoreographer
from package.chart import save_chart
from package.lib.skeleton_extractor import SkeletonExtractor  # noqa: F401
from package.move_tables import load_move_library


def main() -> None:
    parser = argparse.ArgumentParser(description="Draft a dance chart automatically.")
    parser.add_argument("--song", required=True, help="Path to song audio (mp3/wav).")
    parser.add_argument("--dance", required=True, help="Path to reference dance video.")
    parser.add_argument("--out", required=True, help="Output .chart.json path.")
    parser.add_argument("--move-library", default=None,
                        help="Directory with trained MoveTable entries.")
    parser.add_argument("--title", default="", help="Song title override.")
    parser.add_argument("--artist", default="", help="Artist override.")
    parser.add_argument(
        "--beat-offset-sec",
        type=float,
        default=None,
        help="First beat offset in seconds. When provided, beat times are "
             "generated as offset + n * 60 / bpm using the effective BPM.",
    )
    parser.add_argument(
        "--bpm-multiplier",
        type=float,
        default=1.0,
        help="Multiply the detected song BPM before charting/playing. Use 2.0 "
             "for double-time charts or 0.5 for half-time charts.",
    )
    parser.add_argument("--downbeats-only", action="store_true", default=True,
                        help="Only place moves on downbeats (default true).")
    parser.add_argument("--no-downbeats-only", dest="downbeats_only", action="store_false")
    parser.add_argument("--min-quantile", type=float, default=0.55,
                        help="Energy quantile threshold to keep a beat as move.")
    parser.add_argument("--scoring-window-sec", type=float, default=0.5)
    parser.add_argument(
        "--detection-threshold", type=float, default=None,
        help="Override per-move calibrated similarity thresholds.",
    )
    parser.add_argument("--detection-hop-sec", type=float, default=0.10)
    parser.add_argument(
        "--detection-cooldown-sec", type=float, default=None,
        help="Minimum time between detected actions (default: reference duration).",
    )
    parser.add_argument("--exclude-intro-sec", type=float, default=4.0)
    parser.add_argument("--exclude-outro-sec", type=float, default=4.0)
    args = parser.parse_args()
    if args.bpm_multiplier <= 0:
        parser.error("--bpm-multiplier must be greater than 0")

    move_library = None
    model = None
    if args.move_library:
        move_library = load_move_library(args.move_library)
        if not move_library.moves:
            parser.error(f"Move library is empty: {args.move_library}")
        try:
            model = move_library.create_model()
        except ValueError as exc:
            parser.error(str(exc))
        print(
            "Trained moves:",
            ", ".join(
                f"{name}(threshold={move.match_threshold:.3f})"
                for name, move in move_library.moves.items()
            ),
        )

    print("Analyzing song:", args.song)
    beat_grid, onsets = analyze_song(
        args.song,
        beat_offset_sec=args.beat_offset_sec,
        bpm_multiplier=args.bpm_multiplier,
    )
    raw_bpm = beat_grid.bpm / args.bpm_multiplier
    print(f"  bpm={beat_grid.bpm:.1f}  raw_bpm={raw_bpm:.1f}  "
          f"multiplier={args.bpm_multiplier:g}  "
          f"beats={beat_grid.beat_times_sec.shape[0]}  duration={beat_grid.duration_sec:.2f}s")
    if args.beat_offset_sec is not None:
        print(f"  beat_offset={args.beat_offset_sec:.3f}s  regular_grid=on")

    print("Extracting skeleton from dance video:", args.dance)
    with SkeletonExtractor() as ex:
        skel, fps, frame_indices = ex.extract_from_video(
            args.dance,
            return_frame_indices=True,
        )
    print(f"  got skeleton of shape={skel.shape}  fps={fps:.2f}")

    print("Running auto-choreographer ...")
    choreographer = AutoChoreographer(beat_grid, args.song,
                                        song_title=args.title or os.path.basename(args.song),
                                        song_artist=args.artist)
    chart = choreographer.choreograph_from_reference(
        precomputed_skeleton=(skel, fps, frame_indices),
        min_energy_quantile=args.min_quantile,
        scoring_window_sec=args.scoring_window_sec,
        exclude_intro_sec=args.exclude_intro_sec,
        exclude_outro_sec=args.exclude_outro_sec,
        use_downbeats_only=args.downbeats_only,
        move_library=move_library,
        model=model,
        detection_hop_sec=args.detection_hop_sec,
        detection_threshold=args.detection_threshold,
        detection_cooldown_sec=args.detection_cooldown_sec,
    )
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    save_chart(chart, args.out)
    mode = "trained-action detection" if move_library is not None else "energy draft"
    counts = {}
    for move in chart.moves:
        counts[move.move_name] = counts.get(move.move_name, 0) + 1
    print(f"Saved chart to {args.out}  ({len(chart.moves)} moves, mode={mode})")
    print("  detected:", counts or "(none)")


if __name__ == "__main__":
    main()
