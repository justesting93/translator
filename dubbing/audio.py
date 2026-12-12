"""ffmpeg-based decoding and concatenation (no PyAV)."""
import shutil
import subprocess

import numpy as np

TTS_RATE = 24000


class FFmpegError(RuntimeError):
    pass


def ffmpeg_bin() -> str:
    path = shutil.which("ffmpeg")
    if not path:
        raise FFmpegError("找不到 ffmpeg。請先安裝 ffmpeg 並加入 PATH。")
    return path


def _run(args: list[str], stdin: bytes | None = None) -> bytes:
    proc = subprocess.run(args, input=stdin, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    if proc.returncode != 0:
        tail = proc.stderr.decode("utf-8", "replace").strip().splitlines()[-3:]
        raise FFmpegError("ffmpeg 失敗：" + " / ".join(tail))
    return proc.stdout


def decode(path: str, sample_rate: int) -> np.ndarray:
    """Decode any audio file to mono float32 at `sample_rate`."""
    out = _run([ffmpeg_bin(), "-nostdin", "-v", "error", "-i", path,
                "-vn", "-ac", "1", "-ar", str(sample_rate), "-f", "f32le", "-"])
    audio = np.frombuffer(out, dtype=np.float32).copy()
    if audio.size == 0:
        raise FFmpegError(f"音訊檔解碼後係空嘅：{path}")
    return audio


def decode_for_whisper(path: str) -> np.ndarray:
    return decode(path, 16000)


def trim_silence(audio: np.ndarray, threshold: float = 0.004, keep: float = 0.03,
                 rate: int = TTS_RATE) -> np.ndarray:
    """Strip TTS leading/trailing silence so that the inserted gaps are what we hear."""
    loud = np.flatnonzero(np.abs(audio) > threshold)
    if loud.size == 0:
        return audio
    pad = int(keep * rate)
    return audio[max(0, loud[0] - pad): min(audio.size, loud[-1] + pad)]


def concat_to_mp3(parts: list[tuple[str, float]], out_path: str, bitrate: str = "96k") -> float:
    """parts: [(segment_mp3, silence_seconds_after)]. Returns duration in seconds."""
    chunks = []
    for path, gap in parts:
        chunks.append(trim_silence(decode(path, TTS_RATE)))
        if gap > 0:
            chunks.append(np.zeros(int(gap * TTS_RATE), dtype=np.float32))
    audio = np.concatenate(chunks) if chunks else np.zeros(TTS_RATE, dtype=np.float32)
    _run([ffmpeg_bin(), "-nostdin", "-v", "error", "-y", "-f", "f32le", "-ar", str(TTS_RATE),
          "-ac", "1", "-i", "-", "-codec:a", "libmp3lame", "-b:a", bitrate, out_path],
         stdin=audio.astype(np.float32).tobytes())
    return audio.size / TTS_RATE


def duration(path: str) -> float:
    return decode(path, 8000).size / 8000
