# Just-Dance-Like：甩力全开

一个基于摄像头人体骨架的舞蹈节奏游戏原型，玩法目标类似 *Just Dance*，但是**地下艺**）
玩家站在摄像头前跳舞，程序实时提取人体姿态，把最近一段动作和谱面中的
参考动作进行比较，然后给出分数、连击和命中反馈。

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

> 不要直接在 zsh 里运行没有引号的 `pip install numpy>=1.20` 这类命令。
> `>` 可能被 shell 当作重定向符号，生成类似 `=1.20`、`=4.5` 的奇怪文件。
> 用 `requirements.txt` 可以避开这个问题。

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



## 完整使用流程

完整流程分 4 步：

1. 训练参考动作库。
2. 从歌曲和参考舞蹈视频生成草稿谱面。
3. 用编辑器修谱。
4. 打开摄像头游玩。

### 第 1 步：训练参考动作库

**对于常见的技，推荐4拍为一个动作。即一个4个8拍的技由8个动作组成。同一个动作至少添加两个样本**

参考动作库保存在一个目录里，每个动作会生成一个
`<动作名>.movetab.npz` 文件。谱面里的 `move_name` 必须和这些动作名一致。

命令格式：

```bash
python train_moves.py data/ref_moves \
  --bpm BPM --bpm-multiplier MULTIPLIER --beat-offset-sec OFFSET_SEC \
  --add NAME VIDEO IN_BEAT OUT_BEAT DESCRIPTION
```

参数含义：

- `data/ref_moves`：动作库输出目录。
- `--bpm`：训练源视频对应音乐的原始 BPM。（待修改问题：这里要手动给bpm，应该用软件检测会好一些，至少和后面制谱部分是统一的）
- `--bpm-multiplier`：训练视频实际打拍倍率。实际训练 BPM =`--bpm × --bpm-multiplier`；二倍速打填 `2.0`，半速打填 `0.5`。（我训练kzn和I know...的时候都是用的2倍，这是实际测试出来的数值）（此处与后面制谱环节是统一的，制谱自动识别的bpm可能有误，但是**好像**误差都是2倍的关系，故引入multiplier）
- `--beat-offset-sec`：训练源视频第 0 拍相对视频开头的秒数。
- `NAME`：动作名，例如 `wave`、`squat`、`start`。
- `VIDEO`：包含该动作的视频。
- `IN_BEAT` / `OUT_BEAT`：截取片段的起止拍号，可写小数。
- `DESCRIPTION`：描述文本，会写进动作库元数据。

训练脚本会先算 `effective_bpm = bpm × bpm_multiplier`，再用
`offset + beat * 60 / effective_bpm` 把拍号换成秒，并根据视频 fps 换成对应的
视频时间轴帧。动作库会同时保存这个动作占了几拍，后续制谱和游玩会按目标歌曲
BPM 自动伸缩动作窗口。

示例：从两个视频片段训练两个动作。

```bash
python train_moves.py data/ref_moves \
  --bpm 120 --bpm-multiplier 1.0 --beat-offset-sec 0.25 \
  --add wave demos/wave1.mp4 0 4 "arm wave" \
  --add squat demos/squat.mp4 8 12 "body squat"
```

同一个 `NAME` 可以重复添加，程序会把多个样例合并到同一个动作条目里(这个很重要，用于将动作更加generalize，提高识别率)

```bash
python train_moves.py data/ref_moves \
  --bpm 120 --bpm-multiplier 1.0 --beat-offset-sec 0.25 \
  --add wave demos/wave1.mp4 0 4 "arm wave front view" \
  --add wave demos/wave2.mp4 16 20 "arm wave side view"
```

常用参数：

- `--embed-dim 128`：embedding 维度；会写入动作库清单。
- `--target-len 60`：每个动作统一采样到多少帧。
- `--in-channels 2`：默认只使用归一化后的 x/y 坐标。
- `--match-threshold 0.78`：动作检测的最低基础相似度。
- `--threshold-margin 0.03`：检测阈值高于背景相似度的安全余量。
- `--override`：不合并旧动作库，直接重建。谨慎使用。

训练时会把同一来源视频中未标注的片段当成背景负样本，自动校准每个动作的
检测阈值。可用 `--no-auto-background` 关闭，但只有一个动作类别时不建议关闭。

建议：

- 视频里尽量让完整身体入镜。
- 光线要足，背景不要太乱。
- 动作片段尽量只包含一个明确动作短语，例如 4 拍、8 拍或 16 拍。
- `IN_BEAT` / `OUT_BEAT` 要贴合动作相位，尽量从动作准备位后的第一拍开始，
  到动作完成或回到下一段准备位的拍点结束。

### 第 2 步：生成草稿谱面

草稿谱面由歌曲音频和一段完整参考舞蹈视频生成。

```bash
python create_chart.py \
  --song song.mp3 \
  --dance demos/full_reference_dance.mp4 \
  --move-library data/ref_moves \
  --out data/charts/song.chart.json \
  --title "Song Title" \
  --artist "Artist"
```

输出是一个 JSON 谱面文件。自动制谱会做这些事：

- 用 `librosa` 估计原始 BPM，再乘以 `--bpm-multiplier` 得到实际游玩 BPM。
  如果提供 `--beat-offset-sec`，拍点按 `offset + n * 60 / bpm` 生成规则 beat grid（推荐！这样更稳定，而且第0拍刚好就是offset指定的入点）。
- 用 MediaPipe 从参考舞蹈视频里提取骨架。
- 按每个训练动作的 beat 时值，在目标歌曲 BPM 下截取对应长度的参考视频窗口。
- 同时比较正常和镜像姿态，拒绝低于动作阈值的窗口。
- 对连续重复命中做时间去重，再吸附到歌曲拍点并写入真实动作名。

不传 `--move-library` 时才会进入旧的能量草稿模式；该模式只生成名为
`reference` 的候选点，需要手工编辑。

常用参数：

- `--no-downbeats-only`：默认只在每 4 拍的强拍上放动作；加这个参数后可以在所有拍点放动作。

- `--beat-offset-sec 0.5`：第一拍 offset，单位秒。提供后使用规则拍点：
  `offset + n * 60 / 实际BPM`。
  
- `--bpm-multiplier 2.0`：BPM 倍率。实际游玩 BPM =
  原始检测 BPM × 倍率；低 BPM 歌可用 `2.0`，高 BPM 歌可用 `0.5`。
  
- `--min-quantile 0.55`：动作能量阈值。越高，生成的动作越少。

- `--detection-threshold 0.85`：临时覆盖动作库中校准好的检测阈值。

- `--detection-hop-sec 0.1`：旧秒长动作库的扫描步长；beat-based 动作会直接在拍点上检测。

- `--detection-cooldown-sec 1.5`：覆盖自动去重间隔；默认使用动作自身时长。

- `--scoring-window-sec 0.5`：命中窗口半宽，`0.5` 表示目标时间前后 0.5 秒内都可判定。

- `--exclude-intro-sec 4.0`：开头多少秒不生成动作。

- `--exclude-outro-sec 4.0`：结尾多少秒不生成动作。

  **示例⬇️**

```shell
python create_chart.py \
  --song data/songs/kzn.mp3 \
  --dance demos/kzn.mp4 \
  --move-library data/ref_moves \
  --out data/charts/song_debug.chart-kzn.json \
  --beat-offset-sec 9 \
  --exclude-intro-sec 0 \
  --exclude-outro-sec 0 \
  --no-downbeats-only \
  --detection-threshold 0.6 \
	--bpm-multiplier 2.0
```



### 第 3 步：编辑谱面（主要节拍图标对齐的是动作的结束点，chart中看到的也是）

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

- 检查自动检测是否有漏检或误检；能量草稿模式下还要重命名 `reference`。
- 动作名大小写要完全一致。
- 顶部时间轴可以用鼠标左右拖动快进 / 快退，时间轴上会显示当前时间对应的 beat 位置和拍号标尺。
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
- `--window-frames 60`：姿态缓存的基础容量；动作窗口优先按动作拍长和当前 BPM 截取。
- `--pass-threshold 0.5`：总分达到多少算 HIT。（目前识别率较低，可以降低一些）
- `--embed-dim`、`--in-channels`、`--model-seed`：仅用于兼容性检查；实际值从动作库清单读取。
- `--max-seconds 10`：运行指定秒数后自动退出，方便调试。
- `--no-audio`：关闭内置音乐播放，退回无声计时模式。
- `--audio-volume 1.0`：音乐音量倍率。
- `--audio-device 3`：手动指定输出设备编号或名称片段；默认不传，跟随系统默认输出。
- `--list-audio-devices`：列出可用输出设备后退出。
- `--debug-hud`：在摄像头画面上显示当前动作、动作窗口、pose 数量、分数拆解和 MISS 原因。
- `--debug-terminal`：每个动作判定结束后，把该动作的 debug 信息输出到终端 (stdout)。
- `--input-latency-sec 0.2`：摄像头或 OBS 虚拟摄像头比音乐慢时使用。正数表示输入画面滞后于谱面音频。
- `--mirror` / `--no-mirror`：是否允许游玩时匹配左右镜像动作；默认开启。画面方向已经和训练视频一致时，可以用 `--no-mirror` 关闭。

运行时会自动播放 `chart.audio_path` 指向的音乐，并使用音频播放时间作为判定时间。
窗口中按 `Space` 可以暂停 / 继续，按 `q` 或 `Esc` 退出。

如果音乐文件找不到，或者系统没有可用音频输出设备，程序会打印警告并退回无声计时模式。

**示例（使用obs虚拟摄像头测试用）⬇️**

```shell
python play_chart.py --chart data/charts/song_debug.chart-kzn.json --move-library data/ref_moves --cam 1 --debug-hud --debug-terminal --pass-threshold 0.4 --no-mirror
```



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
      "duration_beats": 4.0,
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

针对"moves":[]的一些解释：

- `"beat_sec"`是动作结束的秒
- `"beat_index"`是动作结束的节拍相位（注意beat_index是从0开始算的）
- `"scoring_window_sec"`是判定窗口半宽，表示在beat_sec的左右多少秒内都是可以被判定的
- `"intensity"` 自动制谱时会根据动作能量给一个 `0.0-1.0` 的值，表示这个动作看起来有多“用力/剧烈”。但现在游玩判定逻辑里基本不靠它打分
- `"label"` 目前是备注字段，不参与游玩判定

"scoring_windows"已经被弃用了，但是生成的时候依然会生成。我没有把它删掉，后续如果需要你可以把它加上。

`bpm` 和 `beat_grid.bpm` 保存的是已经乘过 `--bpm-multiplier` 的实际游玩 BPM；
`play_chart.py` 会直接使用这个值，不需要再传倍率。

## 计分方式

每次判定一个谱面动作时，程序会计算：

```text
pose_quality = normalize(0.60 * similarity + 0.15 * trajectory_score)
timing_gate = 0.25 + 0.75 * beat_score
FrameScore.total = pose_quality * timing_gate
```

含义：

- `similarity`：玩家最近动作窗口和参考动作原型的余弦相似度。
- `beat_score`：当前时间离目标节拍越近越高。
- `trajectory_score`：玩家轨迹和动作库中原始参考序列的方向一致性。
- `pass_threshold`：默认 `0.5`。`total >= pass_threshold` 算 HIT，否则 MISS。

每个谱面动作会在整个命中窗口内多次观察，但只用最高分结算一次。窗口边缘的
`timing_gate` 最高只有 0.25，不能再靠姿态分直接命中。谱面动作名不存在时总分为 0。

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
- 当前动作库是旧格式，尚未用 `--override` 重训。
- 自动校准的动作阈值过高，或者训练视频中未标注区域其实也包含该动作。
- 参考动作视频和玩家动作差异太大。
- 训练片段截取范围不准，里面包含了太多无关动作。
- 音乐播放设备不可用，程序退回了无声计时模式，开始时间没有对齐。

调试时建议加 `--debug-hud`，或者用 `--debug-terminal` 在每个动作结算后输出到终端：

```bash
python play_chart.py \
  --chart data/charts/song_edited.chart.json \
  --move-library data/ref_moves \
  --cam 0 \
  --debug-terminal
```

debug 信息里会显示：

- `poses`：当前动作窗口内可用 pose 数；如果低于 5，会显示 `no_window`。
- `sim`：当前窗口和期望动作的相似度。
- `traj`：动作轨迹方向一致性。
- `beat` / `err`：当前评估时间离目标拍点的分数和秒误差。
- `detected`：模型最像的动作名；如果它不是 expected，说明动作类别混淆。
- `reason`：当前 HIT/MISS 的主要原因。

如果 `sim` 很高但 `beat` 很低，优先检查音频/摄像头同步；OBS 虚拟摄像头常见延迟可用
`--input-latency-sec` 试着补偿。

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

### `create_chart.py --move-library` 检测出太多或太少动作怎么办？

先检查训练的 `IN_BEAT/OUT_BEAT` 是否只覆盖一个完整动作短语。误检较多时提高
`--detection-threshold` 或 `--detection-cooldown-sec`；漏检时小幅降低阈值。
更稳妥的做法是给同一动作添加多个样本，并保留自动背景校准。

## 已知限制

- 单样本原型识别仍依赖训练片段质量；复杂舞蹈建议每个动作录制多个样本。
- Beat grid 是单 BPM，不处理整首歌中的复杂变速。
- 当前是轻量确定性运动描述器，不是大规模预训练动作模型。
- 只支持单人姿态；多人同屏时默认取 MediaPipe 返回的第一个人。

## License

MIT.
