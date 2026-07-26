"""Manual Chart editor CLI.

Usage
-----
    python edit_chart.py --chart data/charts/song.chart.json \\
        --move-library data/ref_moves --out data/charts/song_edited.chart.json

Keybindings (also shown on screen)
    i=insert  d=delete  m=rename  w/n=widen/narrow  +/-=shift beat
    Left/Right=step  Up/Down=back/forward 1s  s=save  q=quit
"""

from __future__ import annotations

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from package.editor import edit_chart


def main() -> None:
    parser = argparse.ArgumentParser(description="Iteratively refine a draft Chart.")
    parser.add_argument("--chart", required=True, help="Draft chart .chart.json path.")
    parser.add_argument("--move-library", default=None,
                        help="Directory with trained MoveTable entries.")
    parser.add_argument("--out", default=None,
                        help="Save edited chart to this path (default: --chart).")
    args = parser.parse_args()

    chart = edit_chart(chart_path=args.chart,
                       move_library_dir=args.move_library,
                       out_path=args.out)
    print("Editor closed. Last known state:", chart.title, len(chart.moves), "moves")


if __name__ == "__main__":
    main()
