# Just-Dance-Like — skeleton-based dance rhythm game + chart authoring kit

A lightweight, customizable human-motion rhythm game inspired by *Just Dance*.
Players dance in front of a webcam while the game scores their movement against
a choreographed **Chart**: the chart is drafted automatically from a song's BPM
+ a reference dance video, refined manually, then played back real-time using
[Pose Landmarker + ProtoGCN] embeddings.

> Status: **MVP skeleton** — `v0.1e`
> Tested end-to-end with synthetic audio/skeletons (`python test_pipeline.py`).
> A MediaPlayer audio-skip on the live runtime is currently stubbed; providers
> can still play the soundtrack via an external player.

## Pipeline overview

```
歌曲(MP3) + 舞蹈视频
        |
        +-->  音频分析(BPM/拍点)   package/audio.py
        +-->  Pose提取(骨架序列)   package/lib/skeleton_extractor.py  (MediaPipe Tasks)
        |
        v
自动动作切片与制谱编辑器  package/auto_choreographer.py + package/editor.py
        |
        v
导出 Chart (JSON)        package/chart.py
        |
        v
游戏运行时               package/runtime.py + package/player_ui.py (OpenCV)
   摄像头 -> Pose -> 标准化 -> ProtoGCN embedding -> 跟着 Chart 中参考动作对比
        |
        v
相似度 + 节拍误差 + 轨迹一致性  ->  实时得分 / Combo / 特效反馈
                            package/scoring.py
```

## Project layout

```
just_dance_like/
├── models/pose_landmarker.task      # MediaPipe 姿态模型 (gitignored — see setup)
├── package/
│   ├── __init__.py                  # 顶层导出
│   ├── lib/                          # 复用模块：MediaPipe / ProtoGCN
│   │   ├── skeleton_extractor.py    # video -> (T, 33, 3) normalized skeletons
│   │   ├── protogcn_model.py        # ST-GCN + PrototypeLibrary backbone
│   │   └── dataset.py                # normalize / resample
│   ├── audio.py                     # librosa BPM + BeatGrid
│   ├── move_tables.py               # 参考动作库
│   ├── chart.py                     # 谱面序列化 (ChartMove/ScoringWindow)
│   ├── auto_choreographer.py        # BPM+pose -> 草稿谱
│   ├── editor.py                    # OpenCV 编辑器
│   ├── scoring.py                   # sim+beat+trajectory 加权评分
│   └── runtime.py                   # 摄像头 + 滚动窗口 + 命中判定
├── create_chart.py                  # CLI: 抽谱
├── edit_chart.py                    # CLI: 人工修订
├── train_moves.py                   # CLI: 导入参考动作
├── play_chart.py                    # CLI: 开玩
└── test_pipeline.py                 # E2E synthetic 合成测试
```

## Setup

### System requirements

* Python 3.8+
* Windows / macOS / Linux with a webcam (the editor runs without one)
* FFmpeg recommended for OpenCV video I/O on some systems

### Install Python deps

```bash
pip install mediapipe>=0.10.14 opencv-python>=4.5 torch>=1.10 \
            librosa numpy>=1.20 soundfile
```

### Download the MediaPipe model

The Pose Landmarker `.task` file (~5.7 MB) is **not** bundled (see `.gitignore`).
Download it once into `models/`:

**Windows PowerShell**
```powershell
$cli = New-Object System.Net.WebClient
$cli.DownloadFile(
  "https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_lite/float16/latest/pose_landmarker_lite.task",
  "models\pose_landmarker.task")
```

**Linux / macOS shell**
```bash
mkdir -p models
curl -o models/pose_landmarker.task \
  https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_lite/float16/latest/pose_landmarker_lite.task
```

## Quick start

```bash
# 1) Sanity-test the pipeline (synthetic audio/skeleton, no webcam needed)
python test_pipeline.py

# 2) Train a reference move table from demo videos
python train_moves.py data/ref_moves `
  --add wave demos/wave1.mp4 5 75 "arm wave" `
  --add squat demos/squat.mp4 0 60 "body squat"

# 3) Draft a chart from song + a reference dance video
python create_chart.py `
  --song song.mp3 --dance ref_dance.mp4 `
  --move-library data/ref_moves `
  --out data/charts/song.chart.json

# 4) Manually refine the chart in the OpenCV editor
python edit_chart.py `
  --chart data/charts/song.chart.json `
  --move-library data/ref_moves

# 5) Open the game runtime with webcam
python play_chart.py `
  --chart data/charts/song.chart.json `
  --move-library data/ref_moves --cam 0
```

## Chart format (`v1`)

```json
{
  "format": "just_dance_like.chart.v1",
  "title": "Banger",
  "artist": "DJ E2E",
  "audio_path": "song.mp3",
  "bpm": 120.0,
  "duration_sec": 180.0,
  "moves": [
    { "move_name": "wave", "beat_sec": 0.5,  "beat_index": 1, "scoring_window_sec": 0.5, "intensity": 0.6 },
    { "move_name": "squat","beat_sec": 2.5,  "beat_index": 5, "scoring_window_sec": 0.5, "intensity": 0.8 }
  ],
  "scoring_windows": [
    { "start_sec": 0.0, "end_sec": 1.0, "label": "move" }
  ],
  "beat_grid": { "bpm": 120.0, "beat_times_sec": [0.0, 0.5, 1.0, ...], "duration_sec": 180.0 }
}
```

## Scoring formula

```
FrameScore.total  = w_s * similarity + w_b * beat_score + w_t * trajectory_score
  w_s = 0.6   w_b = 0.25   w_t = 0.15  (re-normalized to sum to 1)
  similarity       : cosine sim of player window embedding to move prototype
  beat_score       : max(0, 1 - |beat_err| / scoring_window_sec)
  trajectory_score : option cosine sim of joint-trajectory deltas vs reference
```

A move is registered as **HIT** when `FrameScore.total >= pass_threshold`
(default `0.5`), increasing combo and score; otherwise combo resets to 0.

## Architecture notes

* **ProtoGCN** will paper-style embed skeleton windows with an uninitialized
  but deterministic ST-GCN backbone. With only a handful of reference clips
  per action we never train the backbone: each labeled example becomes a unit
  prototype vector, and detection is prototype cosine matching.
  switch backbone init to a fully pretrained checkpoint when you gather a
  larger labeled set.
* **Beat grid** is single-BPM across the entire track (no tempo changes).
  Section-level tempo (intro/random drops) can be added in a later iteration.
* **Trajectory consistency** uses only 3 joints (head + both wrists); users with
  more discriminative refs can plug their own `reference_trajectory` directly.
* |audio playback in the live runtime is a TO-DO: the editor will draw the
  waveform (librosa RMS) but the play loop currently does not emit audio.
* | 摄像头：MediaPipe running real-time due. Frame drops cause feather backfill
  via the rolling buffer (default 60 frames).

## Testing

`python test_pipeline.py` runs an end-to-end smoke test that:

1. Synthesizes a 30 s audio beat grid + a 900-frame synthetic dance skeleton.
2. Trains two reference moves (`wave`, `squat`) via :class:`MoveLibrary`.
3. Builds a draft Chart via :class:`AutoChoreographer`.
4. Scores a fake player window through :class:`ScoreEngine`.
5. Round-trips Chart and MoveTable to disk and back.

Expected output ends with `ALL E2E ASSERTIONS PASSED`.

## License

MIT.
