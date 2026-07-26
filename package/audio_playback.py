"""Small audio playback helper used by the editor and live runtime.

The project already uses librosa for decoding/analyzing audio. This module adds
sounddevice output with pause/resume/seek so OpenCV UIs can stay in sync with
the song without shelling out to an external player.
"""

from __future__ import annotations

import os
import threading
from typing import List, Optional, Union

import librosa
import numpy as np


COMMON_OUTPUT_SAMPLE_RATES = (48000, 44100, 96000, 88200, 192000)


class AudioPlaybackError(RuntimeError):
    """Raised when audio cannot be loaded or played."""


def parse_audio_device(device: Optional[Union[int, str]]) -> Optional[Union[int, str]]:
    """Convert CLI device values into a sounddevice-compatible selector."""
    if device is None:
        return None
    if isinstance(device, int):
        return device
    value = str(device).strip()
    if not value:
        return None
    if value.lstrip("-").isdigit():
        return int(value)
    return value


def _valid_sample_rate(value) -> Optional[int]:
    try:
        rate = int(round(float(value)))
    except (TypeError, ValueError, OverflowError):
        return None
    return rate if rate > 0 else None


def output_sample_rate_candidates(
    device_info,
    source_sample_rate: int,
    preferred_sample_rate: Optional[int] = None,
) -> List[int]:
    """Return ordered, de-duplicated rates to try for an output device."""
    raw_rates = [
        preferred_sample_rate,
        device_info.get("default_samplerate"),
        source_sample_rate,
        *COMMON_OUTPUT_SAMPLE_RATES,
    ]
    rates = []
    for value in raw_rates:
        rate = _valid_sample_rate(value)
        if rate is not None and rate not in rates:
            rates.append(rate)
    return rates


def list_output_devices() -> List[str]:
    """Return human-readable output device lines."""
    try:
        import sounddevice as sd
        devices = sd.query_devices()
    except Exception as exc:
        return [f"Could not query audio devices: {exc}"]

    lines = []
    for idx, info in enumerate(devices):
        max_out = int(info.get("max_output_channels", 0))
        if max_out <= 0:
            continue
        default_marker = ""
        try:
            if idx == int(sd.default.device[1]):
                default_marker = " (default)"
        except Exception:
            pass
        native_rate = _valid_sample_rate(info.get("default_samplerate"))
        rate_text = f"  rate={native_rate}Hz" if native_rate is not None else ""
        lines.append(
            f"{idx}: {info.get('name', 'Unknown')}  outputs={max_out}"
            f"{rate_text}{default_marker}"
        )
    if not lines:
        lines.append("No output audio devices found.")
    return lines


def resolve_audio_path(audio_path: str, chart_path: str = "") -> str:
    """Resolve a chart audio path against common project locations.

    Charts produced by ``create_chart.py`` usually store the path exactly as it
    was passed on the command line. Most users run from the project root, but
    this helper also tries paths relative to the chart file.
    """
    if not audio_path:
        return ""
    if os.path.isabs(audio_path):
        return os.path.abspath(audio_path)

    candidates = [os.path.abspath(audio_path)]
    if chart_path:
        chart_dir = os.path.dirname(os.path.abspath(chart_path))
        candidates.extend([
            os.path.abspath(os.path.join(chart_dir, audio_path)),
            os.path.abspath(os.path.join(chart_dir, "..", audio_path)),
            os.path.abspath(os.path.join(chart_dir, "..", "..", audio_path)),
        ])

    seen = set()
    unique = []
    for path in candidates:
        if path not in seen:
            unique.append(path)
            seen.add(path)
    for path in unique:
        if os.path.exists(path):
            return path
    return unique[0]


class AudioPlayer:
    """Decode an audio file and play it through the default output device."""

    def __init__(
        self,
        audio_path: str,
        sample_rate: Optional[int] = None,
        volume: float = 1.0,
        device: Optional[Union[int, str]] = None,
        latency: Union[float, str] = "high",
    ) -> None:
        if not os.path.exists(audio_path):
            raise AudioPlaybackError(f"Audio file not found: {audio_path}")
        try:
            import sounddevice as sd
        except Exception as exc:  # pragma: no cover - depends on local install
            raise AudioPlaybackError(
                "sounddevice is required for audio playback. "
                "Install it with `python -m pip install sounddevice`."
            ) from exc

        self._sd = sd
        self.path = audio_path
        self.device = self._resolve_output_device(parse_audio_device(device))
        self.device_info = self._query_output_device()
        self.device_name = str(self.device_info.get("name", self.device))
        self.latency = latency
        self.volume = float(np.clip(volume, 0.0, 2.0))
        self._lock = threading.RLock()
        self._stream = None
        self._position = 0
        self._playing = False
        self._underflow_count = 0
        self._last_stream_status = ""

        try:
            samples, source_sr = librosa.load(
                audio_path, sr=None, mono=False, dtype=np.float32
            )
        except Exception as exc:
            raise AudioPlaybackError(f"Could not decode audio: {audio_path}") from exc

        if samples.ndim == 1:
            samples = samples[None, :]
        max_channels = int(self.device_info.get("max_output_channels", 0))
        if max_channels <= 0:
            raise AudioPlaybackError(f"Audio device has no output channels: {self.device_name}")
        if max_channels == 1 and samples.shape[0] > 1:
            samples = np.mean(samples, axis=0, keepdims=True, dtype=np.float32)
        elif samples.shape[0] > min(2, max_channels):
            samples = samples[:min(2, max_channels)]

        self.source_sample_rate = int(source_sr)
        self.channels = int(samples.shape[0])
        self.sample_rate = self._negotiate_output_sample_rate(
            source_sample_rate=self.source_sample_rate,
            channels=self.channels,
            preferred_sample_rate=sample_rate,
        )
        if self.sample_rate != self.source_sample_rate:
            try:
                samples = librosa.resample(
                    samples,
                    orig_sr=self.source_sample_rate,
                    target_sr=self.sample_rate,
                    axis=-1,
                    res_type="soxr_hq",
                )
            except Exception as exc:
                raise AudioPlaybackError(
                    f"Could not resample audio from {self.source_sample_rate} "
                    f"to {self.sample_rate} Hz"
                ) from exc

        data = samples.T
        data = np.nan_to_num(data, copy=False)
        self.samples = np.ascontiguousarray(np.clip(data, -1.0, 1.0), dtype=np.float32)
        self.num_frames = int(self.samples.shape[0])
        self.duration_sec = self.num_frames / max(1, self.sample_rate)
        self._fade_frames = max(1, int(round(self.sample_rate * 0.005)))
        self._fade_curve = np.linspace(0.0, 1.0, self._fade_frames, dtype=np.float32)
        self._fade_position = 0

    def _resolve_output_device(self, device: Optional[Union[int, str]]) -> Optional[Union[int, str]]:
        if device is not None:
            return device

        try:
            default_out = int(self._sd.default.device[1])
            if default_out >= 0:
                info = self._sd.query_devices(default_out)
                if int(info.get("max_output_channels", 0)) > 0:
                    return default_out
        except Exception:
            pass

        try:
            devices = self._sd.query_devices()
        except Exception as exc:
            raise AudioPlaybackError(f"Could not query audio devices: {exc}") from exc

        for idx, info in enumerate(devices):
            if int(info.get("max_output_channels", 0)) > 0:
                return idx
        raise AudioPlaybackError(
            "No output audio devices found. Check your system audio settings, "
            "or run with `--list-audio-devices`."
        )

    def _query_output_device(self):
        try:
            return self._sd.query_devices(self.device, kind="output")
        except Exception as exc:
            raise AudioPlaybackError(
                f"Could not use audio output device {self.device!r}: {exc}"
            ) from exc

    def _negotiate_output_sample_rate(
        self,
        source_sample_rate: int,
        channels: int,
        preferred_sample_rate: Optional[int],
    ) -> int:
        candidates = output_sample_rate_candidates(
            self.device_info,
            source_sample_rate=source_sample_rate,
            preferred_sample_rate=preferred_sample_rate,
        )
        errors = []
        for rate in candidates:
            try:
                self._sd.check_output_settings(
                    device=self.device,
                    channels=channels,
                    dtype="float32",
                    samplerate=rate,
                )
            except Exception as exc:
                errors.append(f"{rate}Hz: {exc}")
                continue
            return rate
        details = "; ".join(errors) or "no valid sample-rate candidates"
        raise AudioPlaybackError(
            f"No compatible sample rate for {self.device_name}: {details}"
        )

    @property
    def is_playing(self) -> bool:
        return self._playing

    @property
    def current_time_sec(self) -> float:
        with self._lock:
            return self._position / max(1, self.sample_rate)

    @property
    def underflow_count(self) -> int:
        with self._lock:
            return self._underflow_count

    @property
    def last_stream_status(self) -> str:
        with self._lock:
            return self._last_stream_status

    def play(self, start_sec: Optional[float] = None) -> None:
        """Start or resume playback."""
        if start_sec is not None:
            self.seek(start_sec)
        with self._lock:
            if self._position >= self.num_frames:
                self._position = 0
            self._playing = True
        self._close_stream()
        try:
            self._stream = self._sd.OutputStream(
                samplerate=self.sample_rate,
                channels=self.channels,
                dtype="float32",
                callback=self._callback,
                device=self.device,
                latency=self.latency,
                blocksize=0,
                prime_output_buffers_using_stream_callback=True,
            )
            self._stream.start()
        except Exception as exc:  # pragma: no cover - depends on audio hardware
            with self._lock:
                self._playing = False
            self._close_stream()
            raise AudioPlaybackError(f"Could not start audio output: {exc}") from exc

    def pause(self) -> None:
        """Pause playback and keep the current position."""
        with self._lock:
            self._playing = False
        self._close_stream()

    def stop(self) -> None:
        """Stop playback and seek back to the beginning."""
        self.pause()
        self.seek(0.0)

    def close(self) -> None:
        self.pause()

    def seek(self, seconds: float) -> None:
        seconds = float(np.clip(seconds, 0.0, self.duration_sec))
        with self._lock:
            self._position = int(round(seconds * self.sample_rate))
            self._fade_position = 0

    def toggle(self, start_sec: Optional[float] = None) -> None:
        if self.is_playing:
            self.pause()
        else:
            self.play(self.current_time_sec if start_sec is None else start_sec)

    def _callback(self, outdata, frames, time_info, status) -> None:
        del time_info
        reached_end = False
        outdata.fill(0)
        with self._lock:
            if status:
                self._last_stream_status = str(status)
                if status.output_underflow:
                    self._underflow_count += 1
            pos = self._position
            end = min(pos + frames, self.num_frames)
            if end > pos:
                valid_frames = end - pos
                output = outdata[:valid_frames, :]
                np.multiply(self.samples[pos:end], self.volume, out=output)
                np.clip(output, -1.0, 1.0, out=output)
                fade_count = min(valid_frames, self._fade_frames - self._fade_position)
                if fade_count > 0:
                    fade = self._fade_curve[
                        self._fade_position:self._fade_position + fade_count, None
                    ]
                    np.multiply(output[:fade_count], fade, out=output[:fade_count])
                    self._fade_position += fade_count
            self._position = end
            if end >= self.num_frames:
                self._playing = False
                reached_end = True
        if reached_end:
            raise self._sd.CallbackStop

    def _close_stream(self) -> None:
        stream = self._stream
        self._stream = None
        if stream is None:
            return
        try:
            stream.stop()
        except Exception:
            pass
        try:
            stream.close()
        except Exception:
            pass
