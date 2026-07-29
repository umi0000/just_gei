"""Manual Chart editor: OpenCV timeline UI for revising a draft Chart.

Given a draft chart produced by :mod:`auto_choreographer`, the user can:
  * Scrub along the song's beat grid.
  * Hit ``i`` to insert a new move at the current beat.
  * Hit ``d`` to delete the move nearest the current cursor.
  * Hit ``m`` to (re)assign a move name (typed via keyboard).
  * Hit ``w`` to widen / ``n`` to narrow the scoring window for the
    selected move.
  * Hit ``+``/``-`` to shift the selected move to the next/previous beat.
  * Hit ``Space`` to play/pause the chart audio at the current cursor.
  * Hit ``s`` to save, ``q``/``Esc`` to quit.

A minimal complementary window shows the audio beat ticker via a thin progress
bar while the audio plays through sounddevice when available.

Heavy editing of audio tracks (e.g., inserting tambourine flashes) is out of
scope here; full-featured editing is left for a future iteration. The MVP keeps
the editor close to a parametric refinement of an auto-drafted chart.
"""

from __future__ import annotations

import os
from typing import List, Optional

import cv2
import numpy as np

from .audio import BeatGrid, analyze_song
from .audio_playback import AudioPlaybackError, AudioPlayer, resolve_audio_path
from .chart import Chart, ChartMove, ScoringWindow, load_chart, save_chart
from .move_tables import MoveLibrary


def _frame_to_timecode(seconds: float) -> str:
    m = int(seconds // 60)
    s = int(seconds % 60)
    cs = int((seconds * 100) % 100)
    return f"{m:02d}:{s:02d}.{cs:02d}"


def _draw_timeline(canvas: np.ndarray, chart: Chart, cursor_sec: float,
                   selected_idx: int, audio_waveform: Optional[np.ndarray]) -> None:
    h, w = canvas.shape[:2]
    # Top bar: timeline.
    timeline_h = 80
    cv2.rectangle(canvas, (0, 0), (w, timeline_h), (20, 20, 20), -1)
    if chart.duration_sec > 0:
        cur_x = int(cursor_sec / chart.duration_sec * w)
    else:
        cur_x = 0
    # Audio waveform (down-sampled to width of canvas).
    if audio_waveform is not None and audio_waveform.size > 0:
        peaks = np.interp(np.linspace(0, len(audio_waveform) - 1, w),
                          np.arange(len(audio_waveform)), np.abs(audio_waveform))
        norm = peaks / (peaks.max() + 1e-8) if peaks.max() > 0 else peaks
        for x, amp in enumerate(norm):
            bar_h = int(amp * timeline_h * 0.5)
            cv2.line(canvas, (x, timeline_h // 2 - bar_h),
                     (x, timeline_h // 2 + bar_h), (60, 240, 60), 1)
    # Beat grid marks.
    beats = chart.beat_grid_obj()
    if beats is not None and beats.beat_times_sec.size > 0:
        for t in beats.beat_times_sec:
            if t > chart.duration_sec:
                continue
            x = int(t / chart.duration_sec * w)
            cv2.line(canvas, (x, 0), (x, timeline_h), (60, 60, 60), 1)
        for t in beats.beat_times_sec[::4]:
            if t > chart.duration_sec:
                continue
            x = int(t / chart.duration_sec * w)
            cv2.line(canvas, (x, 0), (x, timeline_h), (120, 120, 120), 1)
    # Cursor line.
    cv2.line(canvas, (cur_x, 0), (cur_x, timeline_h + 200), (255, 255, 255), 2)
    cv2.putText(canvas, _frame_to_timecode(cursor_sec), (cur_x + 5, 18),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)

    # Move markers.
    for i, m in enumerate(chart.moves):
        x = int(m.beat_sec / chart.duration_sec * w) if chart.duration_sec > 0 else 0
        wt = int(m.scoring_window_sec / chart.duration_sec * w / 2) if chart.duration_sec > 0 else 0
        color = (255, 0, 255) if i == selected_idx else (0, 200, 255)
        cv2.rectangle(canvas, (x - wt, timeline_h + 10), (x + wt, timeline_h + 30), color, -1)
        cv2.circle(canvas, (x, timeline_h + 40), 6, color, -1)
        cv2.putText(canvas, m.move_name or "?", (x + 5, timeline_h + 50),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, (240, 240, 240), 1, cv2.LINE_AA)


def _draw_hud(canvas: np.ndarray, state: dict, move_library: MoveLibrary) -> None:
    h, w = canvas.shape[:2]
    cv2.rectangle(canvas, (0, h - 100), (w, h), (0, 0, 0), -1)
    sel_text = state.get("selected_summary", "no move selected")
    lines = [
        f"BPM: {state.get('bpm', 0):.1f}  Moves: {state.get('n_moves', 0)}  "
        f"Selected: {sel_text}  Available moves: {', '.join(move_library.list_moves()) or '(none)'}",
        f"Mode: {state.get('mode', 'navigate')}  Audio: {state.get('audio_status', 'off')}  "
        f"Action input: '{state.get('action_input', '')}'",
        "[i] insert  [d] delete  [m] rename  [w]/[n] widen/narrow  "
        "[+]/[-] shift beat  [<-]/[->] cursor step  [space] play/pause  [s] save  [q] quit",
    ]
    for i, txt in enumerate(lines):
        cv2.putText(canvas, txt, (10, h - 80 + 22 * i),
                     cv2.FONT_HERSHEY_SIMPLEX, 0.5, (220, 220, 220), 1, cv2.LINE_AA)


def edit_chart(
    chart_path: str,
    move_library_dir: Optional[str] = None,
    out_path: Optional[str] = None,
    canvas_w: int = 1280,
    canvas_h: int = 640,
    step_sec: float = 0.1,
    audio_enabled: bool = True,
    audio_volume: float = 1.0,
    audio_device: Optional[str] = None,
) -> Chart:
    """Open an OpenCV window and loop until the user quits.

    Parameters
    ----------
    chart_path : str
        Path of the draft Chart JSON to load.
    move_library_dir : str, optional
        Directory containing the trained MoveTable entries. If None, moves
        are listed as ``(none)`` and any move name can be entered but won't be
        auto-suggested.
    out_path : str, optional
        Save edited Chart to this path (default: ``<chart_path>``).
    """
    chart = load_chart(chart_path)
    out_path = out_path or chart_path

    ml = MoveLibrary()
    if move_library_dir and os.path.isdir(move_library_dir):
        ml.load(move_library_dir)

    audio_path = resolve_audio_path(chart.audio_path, chart.chart_path or chart_path)
    audio_player: Optional[AudioPlayer] = None
    if audio_enabled and audio_path and os.path.exists(audio_path):
        try:
            audio_player = AudioPlayer(audio_path, volume=audio_volume, device=audio_device)
            print(
                f"Loaded audio: {audio_path} ({audio_player.duration_sec:.2f}s, "
                f"{audio_player.sample_rate} Hz, {audio_player.device_name})"
            )
        except AudioPlaybackError as e:
            print("WARN: audio playback disabled:", e)
    elif audio_enabled and chart.audio_path:
        print(f"WARN: audio file not found: {audio_path}")

    # Down-sample waveform from the song file (if available) for visualization.
    audio_waveform = None
    if audio_path and os.path.exists(audio_path):
        import librosa
        try:
            y, _ = librosa.load(audio_path, sr=22050, mono=True,
                                  duration=chart.duration_sec or None)
            audio_waveform = librosa.feature.rms(y=y, frame_length=256, hop_length=64)[0]
        except Exception as e:
            print("WARN: could not load audio waveform:", e)

    canvas = np.zeros((canvas_h, canvas_w, 3), dtype=np.uint8)
    cursor_sec = 0.0
    state = {
        "mode": "navigate", "action_input": "",
        "selected": -1, "n_moves": len(chart.moves),
        "bpm": chart.bpm, "audio_status": "off",
    }

    def _set_cursor(seconds: float, sync_audio: bool = True) -> None:
        nonlocal cursor_sec
        upper = chart.duration_sec or (audio_player.duration_sec if audio_player else 0.0)
        if upper > 0:
            cursor_sec = float(np.clip(seconds, 0.0, upper))
        else:
            cursor_sec = max(0.0, float(seconds))
        if sync_audio and audio_player is not None:
            audio_player.seek(cursor_sec)

    def _select_nearest() -> Optional[ChartMove]:
        nonlocal cursor_sec
        if not chart.moves:
            return None
        idx = int(np.argmin(np.abs([m.beat_sec - cursor_sec for m in chart.moves])))
        state["selected"] = idx
        sel = chart.moves[idx]
        state["selected_summary"] = (
            f"#{idx} '{sel.move_name}' @ {_frame_to_timecode(sel.beat_sec)} "
            f"win={sel.scoring_window_sec:.2f}s int={sel.intensity:.2f}"
        )
        return sel

    try:
        while True:
            if audio_player is not None and audio_player.is_playing:
                _set_cursor(audio_player.current_time_sec, sync_audio=False)

            canvas[:] = 0
            _draw_timeline(canvas, chart, cursor_sec, state.get("selected", -1), audio_waveform)
            # Re-validate selected.
            sel = _select_nearest()
            state["n_moves"] = len(chart.moves)
            if audio_player is None:
                state["audio_status"] = "off"
            else:
                status = "playing" if audio_player.is_playing else "paused"
                if audio_player.underflow_count:
                    status += f" underflow={audio_player.underflow_count}"
                state["audio_status"] = f"{status} {_frame_to_timecode(cursor_sec)}"
            _draw_hud(canvas, state, ml)
            cv2.imshow("JustDanceLike - chart editor", canvas)
            wait_ms = 30 if audio_player is not None and audio_player.is_playing else 0
            raw_key = cv2.waitKeyEx(wait_ms)
            if raw_key < 0:
                continue
            key = raw_key & 0x00FFFFF  # keep arrow key codes intact
            if state["mode"] == "input":
                if key in (0x0D, 0x0A):  # Enter
                    name = state["action_input"].strip()
                    if name and sel is not None:
                        sel.move_name = name
                    state["action_input"] = ""
                    state["mode"] = "navigate"
                elif key == 0x08:  # Backspace
                    state["action_input"] = state["action_input"][:-1]
                elif key == 0x1B or key == ord("q"):
                    state["mode"] = "navigate"
                    state["action_input"] = ""
                else:
                    ch = chr(key) if 0x20 <= key < 0x7F else ""
                    state["action_input"] += ch
                continue

            # Navigate mode keybindings
            if key == ord("q") or key == 0x1B:
                break
            elif key == ord(" "):
                if audio_player is not None:
                    try:
                        audio_player.toggle(cursor_sec)
                    except AudioPlaybackError as e:
                        print("WARN: audio playback disabled:", e)
                        audio_player.close()
                        audio_player = None
            elif key == ord("s"):
                save_chart(chart, out_path)
                print(f"Saved chart -> {out_path}")
            elif key == ord("i"):
                # Insert a new move at the current cursor.
                if chart.beat_grid is not None and chart.beat_grid_obj().beat_times_sec.size:
                    beats = chart.beat_grid_obj().beat_times_sec
                    beat_index = int(np.argmin(np.abs(beats - cursor_sec)))
                else:
                    beat_index = int(round(cursor_sec * chart.bpm / 60.0))
                new_move = ChartMove(
                    move_name="reference", beat_sec=cursor_sec,
                    beat_index=beat_index,
                    scoring_window_sec=0.5, intensity=0.6, label="",
                )
                chart.moves.append(new_move)
                chart.moves.sort(key=lambda m: m.beat_sec)
            elif key == ord("d"):
                if sel is not None and state.get("selected", -1) >= 0:
                    chart.moves.pop(state["selected"])
                    state["selected"] = -1
            elif key == ord("m"):
                if sel is not None:
                    state["mode"] = "input"
                    state["action_input"] = sel.move_name
            elif key == ord("w"):
                if sel is not None:
                    sel.scoring_window_sec = min(2.0, sel.scoring_window_sec + 0.05)
            elif key == ord("n"):
                if sel is not None:
                    sel.scoring_window_sec = max(0.05, sel.scoring_window_sec - 0.05)
            elif key == ord("+") or key == ord("="):
                if sel is not None and chart.beat_grid is not None:
                    beats = chart.beat_grid_obj().beat_times_sec
                    idx = int(np.argmin(np.abs(beats - sel.beat_sec)))
                    new_idx = min(len(beats) - 1, idx + 1)
                    sel.beat_sec = float(beats[new_idx])
                    sel.beat_index = new_idx
            elif key == ord("-") or key == ord("_"):
                if sel is not None and chart.beat_grid is not None:
                    beats = chart.beat_grid_obj().beat_times_sec
                    idx = int(np.argmin(np.abs(beats - sel.beat_sec)))
                    new_idx = max(0, idx - 1)
                    sel.beat_sec = float(beats[new_idx])
                    sel.beat_index = new_idx
            elif key == 0x250000:  # VK_LEFT
                _set_cursor(cursor_sec - step_sec)
            elif key == 0x270000:  # VK_RIGHT
                _set_cursor(cursor_sec + step_sec)
            elif key == 0x260000:  # VK_UP -> back 1 second
                _set_cursor(cursor_sec - 1.0)
            elif key == 0x280000:  # VK_DOWN -> forward 1 second
                _set_cursor(cursor_sec + 1.0)
    finally:
        if audio_player is not None:
            audio_player.close()
        cv2.destroyAllWindows()
    return chart
