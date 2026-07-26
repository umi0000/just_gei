# Just-Dance-Like

一个基于摄像头人体骨架的舞蹈节奏游戏原型，玩法目标类似 *Just Dance*：
玩家站在摄像头前跳舞，程序实时提取人体姿态，把最近一段动作和谱面中的
参考动作进行比较，然后给出分数、连击和命中反馈。

当前项目更准确地说是一个 **MVP 制谱 + 游玩工具包**，不是完整商业游戏：

- 可以从歌曲和参考舞蹈视频生成草稿谱面。
- 可以训练一个小型参考动作库，例如 `wave`、`squat`、`start`。
- 可以用 OpenCV 编辑谱面、改动作名、调整命中窗口。
- 可以在编辑器和游玩运行时直接播放谱面引用的音乐。
- 可以打开摄像头实时识别人体 Pose，并按音乐时间打分。
- ProtoGCN 目前是随机初始化但确定性的特征提取器，没有加载大型预训练权重。

## 运行原理

```text
歌曲音频 + 参考舞蹈视频
        |
        +--> audio.py                 估计 BPM / 拍点
        +--> skeleton_extractor.py    MediaPipe 提取 33 点人体骨架
        |
        v
auto_choreographer.py                 根据参考视频动作能量生成草稿谱面
        |
        v
editor.py                             手动修谱：插入、删除、重命名动作、调整窗口
        |
        v
play_chart.py / runtime.py            摄像头实时 Pose -> 动作窗口 -> ProtoGCN embedding
        |
        v
scoring.py                            和参考动作库比较，计算相似度 / 节拍误差 / 总分
```

运行时会在摄像头画面上显示骨架和调试 HUD：

- `POSE OK`：MediaPipe 在当前帧识别到了人体。
- `NO POSE`：当前帧没有识别到人体。
- `frames=a/b`：总帧数中有多少帧成功识别到 Pose。
- `window=x/y`：当前动作滚动窗口里有多少帧。
- `last HIT/MISS`：最近一次谱面动作的判定。
- `sim`：玩家动作和参考动作的余弦相似度。
- `beat`：当前时间离目标节拍有多近。

## 项目结构

```text
just_dance_like/
├── README.md
├── requirements.txt
├── create_chart.py              # 从歌曲 + 参考舞蹈视频生成草稿谱面
├── edit_chart.py                # 打开 OpenCV 谱面编辑器
├── train_moves.py               # 从视频片段训练参考动作库
├── play_chart.py                # 摄像头实时游玩 / 打分
├── test_pipeline.py             # 无摄像头、无真实音频的合成端到端测试
├── models/
│   └── pose_landmarker.task     # MediaPipe Pose 模型，需单独下载
├── data/
│   ├── ref_moves/               # 参考动作库，保存 *.movetab.npz
│   ├── charts/                  # 谱面 JSON
│   └── songs/                   # 可放歌曲文件
├── demos/                       # 可放参考动作或参考舞蹈视频
└── package/
    ├── audio.py
    ├── audio_playback.py
    ├── auto_choreographer.py
    ├── chart.py
    ├── editor.py
    ├── move_tables.py
    ├── runtime.py
    ├── scoring.py
    └── lib/
        ├── dataset.py
        ├── protogcn_model.py
        └── skeleton_extractor.py
```

注意：`data/` 下的歌曲、视频、谱面、动作库，以及 `models/*.task` 通常都被
`.gitignore` 忽略。换机器或重新 clone 后，需要重新准备这些文件。

## 环境准备

### 1. 进入项目目录

所有命令默认在 `just_dance_like/` 目录内运行：

```bash
cd just_dance_like
```

### 2. 创建并激活虚拟环境

macOS / Linux:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
```

Windows PowerShell:

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
```

### 3. 安装依赖

推荐使用 `requirements.txt`：

```bash
python -m pip install -r requirements.txt
```

不要直接在 zsh 里运行没有引号的 `pip install numpy>=1.20` 这类命令。
`>` 可能被 shell 当作重定向符号，生成类似 `=1.20`、`=4.5` 的奇怪文件。
用 `requirements.txt` 可以避开这个问题。

### 4. 下载 MediaPipe Pose 模型

程序默认从 `models/pose_landmarker.task` 读取模型。如果文件不存在，
`SkeletonExtractor()` 会直接报 `FileNotFoundError`。

macOS / Linux:

```bash
mkdir -p models
curl -L -o models/pose_landmarker.task "https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_lite/float16/latest/pose_landmarker_lite.task"
```

Windows PowerShell:

```powershell
New-Item -ItemType Directory -Force models
Invoke-WebRequest `
  -Uri "https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_lite/float16/latest/pose_landmarker_lite.task" `
  -OutFile "models\pose_landmarker.task"
```

### 5. 先跑合成测试

这个测试不需要摄像头、MP3 或 MediaPipe 模型，适合确认 Python 依赖和核心逻辑可用：

```bash
python test_pipeline.py
```

成功时最后会看到：

```text
ALL E2E ASSERTIONS PASSED
```

## 如果你只想先打开现有本地样例

这个工作目录里如果已经有这些文件：

```text
song.mp3
i_know.mp4
models/pose_landmarker.task
data/ref_moves/*.movetab.npz
data/charts/song.chart.json
```

可以先试运行：

```bash
python play_chart.py --chart data/charts/song.chart.json --move-library data/ref_moves --cam 0
```

按 `q` 或 `Esc` 退出。

本地样例有一个需要注意的点：谱面里的动作名必须和动作库里的名字一致。
例如谱面里如果是 `reference`，但 `data/ref_moves/` 里只有
`start.movetab.npz`，运行时仍会识别人体，但相似度会按缺少参考动作处理，
得分会很低或不合理。可以用编辑器把动作名改成动作库中的真实名字：

```bash
python edit_chart.py --chart data/charts/song.chart.json --move-library data/ref_moves
```

在编辑器里选中动作，按 `m`，输入动作名，例如 `start`，按 Enter，再按 `s` 保存。

## 完整使用流程

完整流程分 4 步：

1. 训练参考动作库。
2. 从歌曲和参考舞蹈视频生成草稿谱面。
3. 用编辑器修谱。
4. 打开摄像头游玩。

### 第 1 步：训练参考动作库

参考动作库保存在一个目录里，每个动作会生成一个
`<动作名>.movetab.npz` 文件。谱面里的 `move_name` 必须和这些动作名一致。

命令格式：

```bash
python train_moves.py data/ref_moves \
  --add NAME VIDEO IN OUT DESCRIPTION
```

参数含义：

- `data/ref_moves`：动作库输出目录。
- `NAME`：动作名，例如 `wave`、`squat`、`start`。
- `VIDEO`：包含该动作的视频。
- `IN` / `OUT`：截取片段的起止帧索引。
- `DESCRIPTION`：描述文本，会写进动作库元数据。

示例：从两个视频片段训练两个动作。

```bash
python train_moves.py data/ref_moves \
  --add wave demos/wave1.mp4 5 75 "arm wave" \
  --add squat demos/squat.mp4 0 60 "body squat"
```

同一个 `NAME` 可以重复添加，程序会把多个样例合并到同一个动作条目里：

```bash
python train_moves.py data/ref_moves \
  --add wave demos/wave1.mp4 5 75 "arm wave front view" \
  --add wave demos/wave2.mp4 10 90 "arm wave side view"
```

常用参数：

- `--embed-dim 128`：ProtoGCN embedding 维度。训练和游玩时要一致。
- `--target-len 60`：每个动作统一采样到多少帧。
- `--in-channels 2`：默认只使用归一化后的 x/y 坐标。
- `--override`：不合并旧动作库，直接重建。谨慎使用。

建议：

- 视频里尽量让完整身体入镜。
- 光线要足，背景不要太乱。
- 动作片段尽量只包含一个明确动作。
- `IN` / `OUT` 当前按提取出的骨架序列切片；如果视频每帧都能识别到人，
  它基本等同于原视频帧号。

### 第 2 步：生成草稿谱面

草稿谱面由歌曲音频和一段完整参考舞蹈视频生成。

```bash
python create_chart.py \
  --song song.mp3 \
  --dance demos/full_reference_dance.mp4 \
  --out data/charts/song.chart.json \
  --title "Song Title" \
  --artist "Artist"
```

输出是一个 JSON 谱面文件。自动制谱会做这些事：

- 用 `librosa` 估计 BPM 和 beat grid。
- 用 MediaPipe 从参考舞蹈视频里提取骨架。
- 计算每个拍点附近的动作能量。
- 选出动作能量较高的拍点，生成 `ChartMove`。

重要限制：当前代码虽然有 `--move-library` 参数，但自动制谱并没有真正用动作库
去匹配动作名。自动生成的动作名默认是 `reference`。所以这一步生成的是草稿，
还需要下一步在编辑器里把动作重命名为动作库中存在的名字。

常用参数：

- `--no-downbeats-only`：默认只在每 4 拍的强拍上放动作；加这个参数后可以在所有拍点放动作。
- `--min-quantile 0.55`：动作能量阈值。越高，生成的动作越少。
- `--scoring-window-sec 0.5`：命中窗口半宽，`0.5` 表示目标时间前后 0.5 秒内都可判定。
- `--exclude-intro-sec 4.0`：开头多少秒不生成动作。
- `--exclude-outro-sec 4.0`：结尾多少秒不生成动作。

示例：生成更密集的谱面。

```bash
python create_chart.py \
  --song song.mp3 \
  --dance demos/full_reference_dance.mp4 \
  --out data/charts/song_dense.chart.json \
  --no-downbeats-only \
  --min-quantile 0.35 \
  --scoring-window-sec 0.6
```

### 第 3 步：编辑谱面

打开编辑器：

```bash
python edit_chart.py --chart data/charts/song.chart.json --move-library data/ref_moves
```

另存为新文件：

```bash
python edit_chart.py \
  --chart data/charts/song.chart.json \
  --move-library data/ref_moves \
  --out data/charts/song_edited.chart.json
```

编辑器默认会加载 `chart.audio_path` 指向的音乐，按 `Space` 播放 / 暂停。
可以用 `--no-audio` 关闭播放，或用 `--audio-volume 0.7` 调整音量。
如果默认输出设备不工作，也可以用 `--list-audio-devices` 查看设备，再用
`--audio-device` 指定。

编辑器按键：

```text
i           在当前时间插入动作
d           删除当前选中的动作
m           重命名当前动作；输入动作名后按 Enter
w           放宽命中窗口
n           收窄命中窗口
+ / =       把当前动作移动到下一个拍点
- / _       把当前动作移动到上一个拍点
Left/Right  时间光标前后移动 0.1 秒
Up/Down     时间光标前后移动 1 秒
Space       播放 / 暂停音乐，播放时光标会跟随音乐
s           保存
q / Esc     退出
```

修谱时最重要的事：

- 把自动生成的 `reference` 改成动作库中真实存在的名字。
- 动作名大小写要完全一致。
- 觉得判定太严就按 `w` 放宽窗口。
- 觉得判定太松就按 `n` 收窄窗口。

### 第 4 步：打开摄像头游玩

```bash
python play_chart.py \
  --chart data/charts/song_edited.chart.json \
  --move-library data/ref_moves \
  --cam 0
```

如果摄像头 0 打不开，可以试：

```bash
python play_chart.py --chart data/charts/song_edited.chart.json --move-library data/ref_moves --cam 1
```

调试时可以限制运行时间：

```bash
python play_chart.py \
  --chart data/charts/song_edited.chart.json \
  --move-library data/ref_moves \
  --cam 0 \
  --max-seconds 10
```

常用参数：

- `--cam 0`：摄像头编号。
- `--window-frames 60`：用于识别动作的滚动窗口长度。
- `--pass-threshold 0.5`：总分达到多少算 HIT。
- `--embed-dim 128`：必须和训练动作库时保持一致。
- `--in-channels 2`：必须和训练动作库时保持一致。
- `--max-seconds 10`：运行指定秒数后自动退出，方便调试。
- `--no-audio`：关闭内置音乐播放，退回无声计时模式。
- `--audio-volume 1.0`：音乐音量倍率。
- `--audio-device 3`：手动指定输出设备编号或名称片段；默认不传，跟随系统默认输出。
- `--list-audio-devices`：列出可用输出设备后退出。

运行时会自动播放 `chart.audio_path` 指向的音乐，并使用音频播放时间作为判定时间。
窗口中按 `Space` 可以暂停 / 继续，按 `q` 或 `Esc` 退出。

如果音乐文件找不到，或者系统没有可用音频输出设备，程序会打印警告并退回无声计时模式。

## 谱面格式

谱面是 JSON 文件，核心字段如下：

```json
{
  "format": "just_dance_like.chart.v1",
  "title": "Song Title",
  "artist": "Artist",
  "audio_path": "song.mp3",
  "bpm": 120.0,
  "duration_sec": 180.0,
  "moves": [
    {
      "move_name": "wave",
      "beat_sec": 12.5,
      "beat_index": 24,
      "scoring_window_sec": 0.5,
      "intensity": 0.8,
      "label": ""
    }
  ],
  "scoring_windows": [
    {
      "start_sec": 12.0,
      "end_sec": 13.0,
      "label": "move"
    }
  ],
  "beat_grid": {
    "bpm": 120.0,
    "beat_times_sec": [0.0, 0.5, 1.0],
    "duration_sec": 180.0
  }
}
```

关键字段：

- `move_name`：动作库中的动作名。必须存在于 `data/ref_moves`。
- `beat_sec`：目标命中时间，单位秒。
- `beat_index`：目标拍点编号。
- `scoring_window_sec`：命中窗口半宽。
- `beat_grid`：整首歌的拍点列表。

## 计分方式

每次判定一个谱面动作时，程序会计算：

```text
FrameScore.total = w_s * similarity + w_b * beat_score + w_t * trajectory_score

w_s = 0.60
w_b = 0.25
w_t = 0.15
```

含义：

- `similarity`：玩家最近动作窗口和参考动作原型的余弦相似度。
- `beat_score`：当前时间离目标节拍越近越高。
- `trajectory_score`：轨迹一致性；当前运行时没有传入参考轨迹时默认为 1.0。
- `pass_threshold`：默认 `0.5`。`total >= pass_threshold` 算 HIT，否则 MISS。

如果谱面中的动作名在动作库里找不到，`similarity` 会是 0。

## 常见问题

### `ModuleNotFoundError: No module named 'numpy'` 或 `No module named 'cv2'`

说明当前命令用的 Python 不是安装过依赖的环境。重新激活虚拟环境，然后安装依赖：

```bash
source .venv/bin/activate
python -m pip install -r requirements.txt
```

Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

### `Pose Landmarker model not found`

确认模型文件在这里：

```text
just_dance_like/models/pose_landmarker.task
```

如果没有，按上面的“下载 MediaPipe Pose 模型”步骤重新下载。

### 摄像头窗口打开了，但一直显示 `NO POSE`

可以按顺序检查：

- 人是否完整入镜，尤其是头、肩、髋、手臂。
- 光线是否足够。
- 摄像头是否被其他软件占用。
- macOS / Windows 是否给终端或 Python 摄像头权限。
- `--cam` 编号是否正确，可以试 `--cam 1`、`--cam 2`。

### 显示 `POSE OK`，但动作分数很低

通常是以下原因之一：

- 谱面里的 `move_name` 不在动作库里。
- 训练动作库和游玩时的 `--embed-dim` 或 `--in-channels` 不一致。
- 参考动作视频和玩家动作差异太大。
- 训练片段截取范围不准，里面包含了太多无关动作。
- 音乐播放设备不可用，程序退回了无声计时模式，开始时间没有对齐。

### 编辑器或运行时没有声音

可以按顺序检查：

- 是否安装了 `sounddevice`：`python -m pip install -r requirements.txt`。
- `chart.audio_path` 指向的音乐文件是否存在。
- 系统默认音频输出设备是否可用。
- 是否传了 `--no-audio`。
- 终端里是否打印了 `audio playback disabled` 或 `audio file not found`。

先列出程序能看到的音频输出设备：

```bash
python play_chart.py --list-audio-devices
```

编辑器也可以用同样的方式列设备：

```bash
python edit_chart.py --list-audio-devices
```

如果输出是 `No output audio devices found.`，说明当前运行环境没有暴露系统音频输出。
在这种情况下，换到本机普通终端运行项目，或检查系统声音输出设备。

如果能看到设备编号，可以手动指定：

```bash
python play_chart.py \
  --chart data/charts/song_edited.chart.json \
  --move-library data/ref_moves \
  --cam 0 \
  --audio-device 3
```

### 音乐有爆音、断续声或杂音

播放器启动时会查询当前输出设备，并协商该设备真正支持的采样率；不会写死
44.1、48 或 96 kHz。默认跟随系统输出设备，只有排查设备选择问题时才需要传
`--audio-device`。播放器同时使用稳定性优先的音频缓冲。
运行时 HUD 如果出现 `underflow=N`，表示动作识别负载导致音频缓冲来不及补充；
可以关闭其他占用 CPU 的程序，或减小 `--window-frames` 后再试。

如果没有 `underflow`，但声音明显失真，先降低音量排除削波：

```bash
python play_chart.py \
  --chart data/charts/song_edited.chart.json \
  --move-library data/ref_moves \
  --audio-volume 0.7
```

### MediaPipe / Matplotlib 提示缓存目录不可写

有些环境会打印类似 `.matplotlib is not a writable directory` 或
`Fontconfig error: No writable cache directories` 的警告。通常不影响运行，
只是第一次导入会慢。可以设置一个可写缓存目录：

macOS / Linux:

```bash
mkdir -p .cache/matplotlib
export MPLCONFIGDIR="$PWD/.cache/matplotlib"
```

Windows PowerShell:

```powershell
New-Item -ItemType Directory -Force .cache\matplotlib
$env:MPLCONFIGDIR = "$PWD\.cache\matplotlib"
```

### `create_chart.py --move-library` 为什么没有自动识别动作名？

这是当前代码的限制。`create_chart.py` 接收这个参数，但
`AutoChoreographer` 目前只根据动作能量决定哪里放动作，并没有把每个动作
自动分类成动作库中的名称。因此需要在 `edit_chart.py` 里手动把动作名改正确。

## 开发验证

基础语法检查：

```bash
python -m py_compile \
  play_chart.py \
  create_chart.py \
  edit_chart.py \
  train_moves.py \
  package/audio_playback.py \
  package/runtime.py \
  package/scoring.py
```

端到端合成测试：

```bash
python test_pipeline.py
```

## 已知限制

- 自动制谱目前只生成候选动作时间，不自动给动作分类。
- Beat grid 是单 BPM，不处理整首歌中的复杂变速。
- ProtoGCN 没有加载预训练权重，动作识别更适合作为原型验证。
- 只支持单人姿态；多人同屏时默认取 MediaPipe 返回的第一个人。

## License

MIT.
