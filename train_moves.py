"""Train reference move tables by importing videos and tagging them.

Usage
-----
    # Each --add takes NAME VIDEO IN OUT DESCRIPTION.
    python train_moves.py data/ref_moves \\
        --add wave demos/wave1.mp4 5 75 "front wave" \\
        --add wave demos/wave2.mp4 10 80 "side wave" \\
        --add punch demos/punch.mp4 0 60 "punch"

All entries with the same ``--add`` name are merged into a single MoveTable.
The trained move library is saved (and merged with whatever is already on disk).
"""

from __future__ import annotations

import argparse
import os
import sys
from collections import defaultdict

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from package.lib.skeleton_extractor import SkeletonExtractor
from package.lib.protogcn_model import DEFAULT_MODEL_SEED
from package.move_tables import (
    DEFAULT_MATCH_THRESHOLD,
    DEFAULT_TARGET_LEN,
    MoveLibrary,
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train reference moves from demo videos.")
    parser.add_argument("move_library_dir", help="Directory to save the MoveTable .npz files.")
    parser.add_argument("--add", nargs=5, action="append",
                        metavar=("NAME", "VIDEO", "IN", "OUT", "DESCRIPTION"),
                        help="Add a video clip as a new (or appended) move entry. "
                             "IN/OUT are frame indices.",
                        default=[])
    parser.add_argument("--embed-dim", type=int, default=None)
    parser.add_argument("--target-len", type=int, default=None)
    parser.add_argument("--in-channels", type=int, default=None, choices=[2, 3])
    parser.add_argument("--model-seed", type=int, default=None)
    parser.add_argument(
        "--match-threshold", type=float, default=DEFAULT_MATCH_THRESHOLD,
        help="Minimum action similarity before background calibration.",
    )
    parser.add_argument(
        "--threshold-margin", type=float, default=0.03,
        help="Required margin above observed background similarities.",
    )
    parser.add_argument(
        "--no-auto-background", action="store_true",
        help="Do not use unlabeled parts of each source video as negative clips.",
    )
    parser.add_argument("--max-background-clips", type=int, default=48)
    parser.add_argument("--override", action="store_true",
                        help="Replace existing library instead of merging (use sparingly).")
    args = parser.parse_args()

    os.makedirs(args.move_library_dir, exist_ok=True)

    manifest_exists = os.path.exists(
        os.path.join(args.move_library_dir, MoveLibrary.MANIFEST)
    )
    lib = MoveLibrary()
    if not args.override:
        lib.load(args.move_library_dir)
    if lib.legacy:
        parser.error(
            "The existing library uses the legacy random encoder and cannot be "
            "extended safely. Re-run with --override and all desired --add entries."
        )
    if args.override or (not manifest_exists and not lib.moves):
        lib = MoveLibrary(
            target_len=args.target_len or DEFAULT_TARGET_LEN,
            in_channels=args.in_channels or 2,
            embed_dim=args.embed_dim or 128,
            model_seed=(
                DEFAULT_MODEL_SEED if args.model_seed is None else args.model_seed
            ),
        )
    else:
        requested = {
            "target_len": args.target_len,
            "in_channels": args.in_channels,
            "embed_dim": args.embed_dim,
            "model_seed": args.model_seed,
        }
        mismatches = [
            f"{key}={value} (library has {getattr(lib, key)})"
            for key, value in requested.items()
            if value is not None and value != getattr(lib, key)
        ]
        if mismatches:
            parser.error("Encoder options do not match the existing library: " + ", ".join(mismatches))
    print(f"Library before training:", lib.list_moves())

    model = lib.create_model()

    if not args.add:
        print("No --add entries given. Use --help.")
        return

    entries_by_video = defaultdict(list)
    for entry in args.add:
        name, video, in_frame_str, out_frame_str, desc = entry
        entries_by_video[video].append(
            (name, int(in_frame_str), int(out_frame_str), desc)
        )

    extracted = {}
    successful = []
    with SkeletonExtractor() as extractor:
        for video, entries in entries_by_video.items():
            if not os.path.exists(video):
                print(f"  ! Skipping (video missing): {video}")
                continue
            skel, fps = extractor.extract_from_video(video)
            extracted[video] = (skel, fps)
            if skel.shape[0] == 0:
                print(f"  ! No poses found in {video}")
                continue

            for name, in_frame, out_frame, desc in entries:
                start = max(0, in_frame)
                end = min(len(skel), out_frame)
                if end - start < 5:
                    print(
                        f"  ! Skipping '{name}': [{in_frame}-{out_frame}] leaves "
                        f"fewer than 5 detected-pose frames"
                    )
                    continue
                seq = skel[start:end]
                lib.add_move(
                    name=name,
                    sequence=seq,
                    model=model,
                    description=desc,
                    source_fps=fps,
                    match_threshold=args.match_threshold,
                )
                successful.append((name, video, start, end))
                print(
                    f"  + Added '{name}' example from {os.path.basename(video)} "
                    f"[{start}-{end}]  source_count={lib.moves[name].source_count}"
                )

    if not successful:
        parser.error("No valid training clips were added; the library was not saved.")

    if not args.no_auto_background:
        labeled_by_video = defaultdict(list)
        for _, video, start, end in successful:
            labeled_by_video[video].append((start, end))
        negatives_by_name = defaultdict(list)
        for name, video, start, end in successful:
            skel, _ = extracted[video]
            clip_len = end - start
            step = max(5, clip_len // 2)
            for candidate_start in range(0, max(1, len(skel) - clip_len + 1), step):
                candidate_end = candidate_start + clip_len
                overlaps_label = any(
                    candidate_start < label_end and candidate_end > label_start
                    for label_start, label_end in labeled_by_video[video]
                )
                if overlaps_label:
                    continue
                negatives_by_name[name].append(skel[candidate_start:candidate_end])
                if len(negatives_by_name[name]) >= args.max_background_clips:
                    break

        for name in sorted({record[0] for record in successful}):
            threshold = lib.calibrate_match_threshold(
                name,
                negatives_by_name[name],
                model,
                base_threshold=args.match_threshold,
                margin=args.threshold_margin,
            )
            print(
                f"  = Calibrated '{name}' threshold={threshold:.3f} "
                f"from {len(negatives_by_name[name])} background clips"
            )

    lib.save(args.move_library_dir)
    print(
        "Saved library:", lib.list_moves(),
        f"encoder={lib.encoder_version} target_len={lib.target_len} seed={lib.model_seed}",
    )


if __name__ == "__main__":
    main()
