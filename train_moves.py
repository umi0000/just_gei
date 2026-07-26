"""Train reference move tables by importing videos and tagging them.

Usage
-----
    # Annotate one move at a time, providing the move name and the in/out points.
    python train_moves.py data/ref_moves \\
        --add wave --video demos/wave1.mp4 --in 5 --out 75 \\
        --add wave --video demos/wave2.mp4 --in 10 --out 80 \\
        --add punch --video demos/punch.mp4 --in 0 --out 60

All entries with the same ``--add`` name are merged into a single MoveTable.
The trained move library is saved (and merged with whatever is already on disk).
"""

from __future__ import annotations

import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from package.lib.skeleton_extractor import SkeletonExtractor
from package.lib.protogcn_model import ProtoGCN
from package.move_tables import MoveLibrary


def main() -> None:
    parser = argparse.ArgumentParser(description="Train reference moves from demo videos.")
    parser.add_argument("move_library_dir", help="Directory to save the MoveTable .npz files.")
    parser.add_argument("--add", nargs=5, action="append",
                        metavar=("NAME", "VIDEO", "IN", "OUT", "DESCRIPTION"),
                        help="Add a video clip as a new (or appended) move entry. "
                             "IN/OUT are frame indices.",
                        default=[])
    parser.add_argument("--embed-dim", type=int, default=128)
    parser.add_argument("--target-len", type=int, default=60)
    parser.add_argument("--in-channels", type=int, default=2, choices=[2, 3])
    parser.add_argument("--override", action="store_true",
                        help="Replace existing library instead of merging (use sparingly).")
    args = parser.parse_args()

    os.makedirs(args.move_library_dir, exist_ok=True)

    lib = MoveLibrary()
    if not args.override:
        lib.load(args.move_library_dir)
    print(f"Library before training:", lib.list_moves())

    model = ProtoGCN(in_channels=args.in_channels, embed_dim=args.embed_dim)

    if not args.add:
        print("No --add entries given. Use --help.")
        return

    # First, extract skeletons (cached implicitly via SkeletonExtractor; for
    # repeated usage on long videos you can pre-extract with extract_skeletons.py).
    with SkeletonExtractor() as extractor:
        for entry in args.add:
            name, video, in_frame_str, out_frame_str, desc = entry
            in_frame = int(in_frame_str)
            out_frame = int(out_frame_str)
            if not os.path.exists(video):
                print(f"  ! Skipping (video missing): {video}")
                continue
            skel, fps = extractor.extract_from_video(video)
            if skel.shape[0] == 0:
                print(f"  ! No poses found in {video}")
                continue
            seq = skel[in_frame:out_frame]
            lib.add_move(name=name, sequence=seq, model=model,
                         target_len=args.target_len, description=desc)
            print(f"  + Added '{name}' example from {os.path.basename(video)} "
                  f"[{in_frame}-{out_frame}]  source_count={lib.moves[name].source_count}")

    lib.save(args.move_library_dir)
    print("Saved library:", lib.list_moves())


if __name__ == "__main__":
    main()
