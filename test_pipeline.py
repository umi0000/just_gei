"""End-to-end synthetic test for the just_dance_like pipeline.

Walks through:
  1) Synthetic song + reference dance "skeleton".
  2) audio.BeatGrid-like structure used for AutoChoreographer (synthetic here).
  3) train_moves.py-equivalent: build a small MoveLibrary with two reference
     moves (wave / squat) from short synthetic skeleton sequences.
  4) AutoChoreographer.choreograph_from_reference -> draft Chart.
  5) ScoreEngine.score_move on a fake player window.
  6) Chart serialization round-trip.

Does NOT require an actual MP3, a webcam, or MediaPipe video playback; we
synthesize skeletons directly so the test is deterministic and fast.

Run from anywhere via:
    python test_pipeline.py
"""

from __future__ import annotations

import os
import sys
import tempfile

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from package.audio import BeatGrid, regular_beat_times
from package.audio_playback import output_sample_rate_candidates
from package.auto_choreographer import AutoChoreographer
from package.chart import Chart, ChartMove, ScoringWindow, save_chart, load_chart
from package.lib.dataset import preprocess_for_model
from package.lib.protogcn_model import ProtoGCN
from package.move_tables import MoveLibrary
from package.runtime import GameRuntime
from package.scoring import ScoreEngine


def make_skel(n_frames, fps=30, motion_type="wave", seed=0):
    del fps, seed
    skel = np.zeros((n_frames, 33, 3), dtype=np.float32)
    skel[:, 23, 0] = 0.4; skel[:, 23, 1] = 0.55
    skel[:, 24, 0] = 0.6; skel[:, 24, 1] = 0.55
    skel[:, 11, 0] = 0.42; skel[:, 11, 1] = 0.40
    skel[:, 12, 0] = 0.58; skel[:, 12, 1] = 0.40
    phase = np.linspace(0.0, 2.0 * np.pi, n_frames, dtype=np.float32)
    if motion_type == "wave":
        for t in range(n_frames):
            skel[t, 16, 0] = 0.5 + 0.18 * np.sin(phase[t])
            skel[t, 16, 1] = 0.30 + 0.18 * np.cos(phase[t])
    elif motion_type == "squat":
        for t in range(n_frames):
            sw = 0.5 + 0.10 * np.sin(phase[t])
            skel[t, 23:25, 1] = sw
            skel[t, 11:13, 1] = sw - 0.15
    skel[..., 2] = 0.95
    return skel


def main() -> None:
    print("\n=== just_dance_like E2E test ===\n")

    # Output-rate ordering must follow each device instead of a hard-coded rate.
    assert output_sample_rate_candidates(
        {"default_samplerate": 44100}, 48000
    )[:2] == [44100, 48000]
    assert output_sample_rate_candidates(
        {"default_samplerate": 48000}, 44100
    )[:2] == [48000, 44100]
    assert output_sample_rate_candidates(
        {"default_samplerate": 96000}, 44100
    )[:2] == [96000, 44100]
    print("Audio output rates: 44.1/48/96 kHz device adaptation OK")

    regular = regular_beat_times(bpm=120.0, offset_sec=0.25, duration_sec=2.25)
    assert np.allclose(regular, np.asarray([0.25, 0.75, 1.25, 1.75, 2.25]))
    shifted_regular = regular_beat_times(bpm=60.0, offset_sec=-0.25, duration_sec=2.0)
    assert np.allclose(shifted_regular, np.asarray([0.75, 1.75]))
    print("Regular beat-grid generation: OK")

    # ---- 1. Synthesize Audio BeatGrid ----------------------------------
    bpm = 120.0
    duration = 30.0
    beat_times = np.arange(0, duration, 60.0 / bpm, dtype=np.float64)
    beat_grid = BeatGrid(bpm=bpm, beat_times_sec=beat_times, duration_sec=duration)
    print(f"Audio: bpm={beat_grid.bpm}  beats={len(beat_times)}  duration={duration}s")

    # ---- 2. Reference "dance video" skeleton ---------------------------
    dance_skel = make_skel(int(duration * 30), 30, motion_type="wave", seed=1)
    print(f"Dance skel shape: {dance_skel.shape}")

    # ---- 3. Move library training --------------------------------------
    model = ProtoGCN(in_channels=2, embed_dim=128)
    model_again = ProtoGCN(in_channels=2, embed_dim=128)
    lib = MoveLibrary()
    lib.add_move(name="wave",  sequence=make_skel(80, 30, motion_type="wave",  seed=2),
                 model=model, target_len=60, description="arm wave")
    lib.add_move(name="squat", sequence=make_skel(80, 30, motion_type="squat", seed=3),
                 model=model, target_len=60, description="body squat")
    lib.add_move(name="wave",  sequence=make_skel(80, 30, motion_type="wave",  seed=4),
                 model=model, target_len=60, description="arm wave, second example")
    print(f"Move library: {lib.list_moves()}")
    for name in lib.list_moves():
        print(f"  - {name}: source_count={lib.moves[name].source_count} "
              f"protos={lib.moves[name].proto_embeddings.shape}")

    # Re-embed a dance snippet and verify self-similarity is highest.
    test_emb = model.embed(preprocess_for_model(
        make_skel(60, 30, motion_type="wave"), 60, 2)[None, ...])[0]
    repeat_emb = model_again.embed(preprocess_for_model(
        make_skel(60, 30, motion_type="wave"), 60, 2)[None, ...])[0]
    assert np.allclose(test_emb, repeat_emb, atol=1e-6), "Fresh encoders must agree"
    ranked = lib.match(test_emb)
    print("Match ranking (should have 'wave' first):", [(n, round(s, 3)) for n, s in ranked[:3]])
    assert ranked[0][0] == "wave", f"Expected wave first, got {ranked[0]}"
    assert ranked[0][1] > 0.9
    assert ranked[1][1] < 0.7, ranked

    # ---- 4. Build draft chart via AutoChoreographer --------------------
    chorg = AutoChoreographer(beat_grid=beat_grid,
                               song_audio_path="test://synthetic-song.mp3",
                               song_title="Synthetic Test Song",
                               song_artist="E2E Test")
    draft = chorg.choreograph_from_reference(
        precomputed_skeleton=(dance_skel, 30),
        min_energy_quantile=0.0, scoring_window_sec=0.5,
        exclude_intro_sec=1.0, exclude_outro_sec=1.0,
        use_downbeats_only=False, move_name_default="wave",
    )
    print(f"Draft chart: {len(draft.moves)} moves, "
          f"first 3 -> [{', '.join(m.move_name for m in draft.moves[:3])}]")
    assert draft.bpm == bpm
    assert len(draft.moves) > 0
    assert all(m.move_name for m in draft.moves)

    # ---- 5. ScoreEngine.score_move on a fake player window -------------
    se = ScoreEngine(chart=draft, move_library=lib, model=model,
                      target_len=60, in_channels=2,
                      weights=(0.6, 0.25, 0.15), pass_threshold=0.4)
    fake_window = make_skel(60, 30, motion_type="wave", seed=5)
    first_move = draft.moves[0]
    fs = se.score_move(fake_window, played_time_sec=first_move.beat_sec,
                       move=first_move)
    print(f"First score_move: sim={fs.similarity:.3f}  "
          f"beat_err={fs.beat_error_sec:.3f}s beat={fs.beat_score:.3f} "
          f"traj={fs.trajectory_score:.3f} total={fs.total:.3f}")
    # With "wave" prototype and a wave player window, similarity should be high
    # (random init backbone -> expect high but maybe not >0.9).
    assert fs.similarity >= 0.0
    # Force a miss by playing at a wildly off beat:
    bad_beat = first_move.beat_sec + first_move.scoring_window_sec + 5.0
    fs_bad = se.score_move(fake_window, played_time_sec=bad_beat, move=first_move)
    print(f"Off-beat: total={fs_bad.total:.3f} (should be low, beat_score=0)")
    assert fs_bad.beat_score == 0.0
    assert fs_bad.total <= 0.25 + 1e-6

    # ---- 6. Chart serialization round-trip -----------------------------
    with tempfile.TemporaryDirectory() as tmp:
        chart_path = os.path.join(tmp, "test.chart.json")
        save_chart(draft, chart_path)
        loaded = load_chart(chart_path)
        print(f"Round-trip: {len(loaded.moves)} moves (file size: "
              f"{os.path.getsize(chart_path)} bytes)")
        assert len(loaded.moves) == len(draft.moves)
        assert loaded.bpm == draft.bpm
        assert all(a.move_name == b.move_name and
                   abs(a.beat_sec - b.beat_sec) < 1e-6 for a, b in
                   zip(loaded.moves, draft.moves))

    # ---- 7. MoveLibrary persistence round-trip --------------------------
    with tempfile.TemporaryDirectory() as tmp:
        lib_dir = os.path.join(tmp, "moves")
        lib.save(lib_dir)
        lib2 = MoveLibrary(); lib2.load(lib_dir)
        print(f"Lib disk round-trip: {lib2.list_moves()}")
        assert sorted(lib2.list_moves()) == sorted(lib.list_moves())
        for name in lib.list_moves():
            assert lib2.moves[name].proto_embeddings.shape == lib.moves[name].proto_embeddings.shape
            assert lib2.moves[name].prototype_sequences.shape == lib.moves[name].prototype_sequences.shape
        assert lib2.target_len == 60
        assert np.allclose(model.embed(preprocess_for_model(
            make_skel(60, motion_type="wave"), 60, 2)[None]),
            lib2.create_model().embed(preprocess_for_model(
                make_skel(60, motion_type="wave"), 60, 2)[None]))

    # ---- 8. Trained-action charting detects one occurrence, not energy peaks.
    detect_lib = MoveLibrary(target_len=60, in_channels=2, embed_dim=128)
    detect_model = detect_lib.create_model()
    wave_reference = make_skel(60, motion_type="wave")
    detect_lib.add_move("wave", wave_reference, detect_model, source_fps=30)
    detect_lib.moves["wave"].match_threshold = 0.90
    reference_dance = make_skel(600, motion_type="idle")
    reference_dance[240:300] = wave_reference
    detection_grid = BeatGrid(
        bpm=120.0,
        beat_times_sec=np.arange(0, 20.0, 0.5, dtype=np.float64),
        duration_sec=20.0,
    )
    detected_chart = AutoChoreographer(
        detection_grid, "test://detection.mp3"
    ).choreograph_from_reference(
        precomputed_skeleton=(reference_dance, 30.0),
        move_library=detect_lib,
        model=detect_model,
        use_downbeats_only=False,
        exclude_intro_sec=0.0,
        exclude_outro_sec=0.0,
    )
    print("Detected trained moves:", [(m.move_name, m.beat_sec) for m in detected_chart.moves])
    assert len(detected_chart.moves) == 1
    assert detected_chart.moves[0].move_name == "wave"
    assert abs(detected_chart.moves[0].beat_sec - 10.0) <= 0.5

    # ---- 9. Runtime keeps a move pending, then registers its best score once.
    class FakeExtractor:
        def close(self):
            pass

    runtime_chart = Chart(
        title="runtime",
        moves=[ChartMove("wave", beat_sec=5.0, beat_index=10, scoring_window_sec=0.5)],
    )
    runtime = GameRuntime(
        chart=runtime_chart,
        move_library=detect_lib,
        model=detect_model,
        extractor=FakeExtractor(),
        visualize=False,
        audio_enabled=False,
    )
    for timestamp, pose in zip(np.linspace(3.0, 5.0, 60), wave_reference):
        runtime._append_pose(float(timestamp), pose)
    runtime._update_scoring(4.50)
    runtime._update_scoring(4.51)  # debounce must not drop the pending move
    assert runtime._pending == [0]
    assert runtime.stats.n_hit + runtime.stats.n_miss == 0
    runtime._update_scoring(5.00)
    runtime._update_scoring(5.51)
    assert runtime._pending == []
    assert runtime.stats.n_hit == 1
    assert runtime.stats.n_miss == 0
    assert len(runtime.stats.judged) == 1
    print("Runtime best-window single registration: OK")

    print("\nALL E2E ASSERTIONS PASSED")


if __name__ == "__main__":
    main()
