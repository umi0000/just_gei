"""Manual Chart editor CLI.

Usage
-----
    python edit_chart.py --chart data/charts/song.chart.json \\
        --move-library data/ref_moves --out data/charts/song_edited.chart.json

Keybindings (also shown on screen)
    i=insert  d=delete  m=rename  w/n=widen/narrow  +/-=shift beat
    Left/Right=step  Up/Down=back/forward 1s  Space=play/pause
    Mouse drag top timeline=seek  s=save  q=quit
"""

from __future__ import annotations

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from package.audio_playback import list_output_devices
from package.editor import edit_chart


def main() -> None:
    parser = argparse.ArgumentParser(description="Iteratively refine a draft Chart.")
    parser.add_argument("--chart", help="Draft chart .chart.json path.")
    parser.add_argument("--move-library", default=None,
                        help="Directory with trained MoveTable entries.")
    parser.add_argument("--out", default=None,
                        help="Save edited chart to this path (default: --chart).")
    parser.add_argument("--no-audio", action="store_true",
                        help="Disable built-in chart audio playback.")
    parser.add_argument("--audio-volume", type=float, default=1.0,
                        help="Audio playback volume multiplier (default 1.0).")
    parser.add_argument("--audio-device", default=None,
                        help="Output device index or name substring for sounddevice.")
    parser.add_argument("--list-audio-devices", action="store_true",
                        help="List available output audio devices and exit.")
    args = parser.parse_args()

    if args.list_audio_devices:
        print("Output audio devices:")
        for line in list_output_devices():
            print("  " + line)
        return

    if not args.chart:
        parser.error("--chart is required unless --list-audio-devices is used")

    chart = edit_chart(chart_path=args.chart,
                       move_library_dir=args.move_library,
                       out_path=args.out,
                       audio_enabled=not args.no_audio,
                       audio_volume=args.audio_volume,
                       audio_device=args.audio_device)
    print("Editor closed. Last known state:", chart.title, len(chart.moves), "moves")


if __name__ == "__main__":
    main()
