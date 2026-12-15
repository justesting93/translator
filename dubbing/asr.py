"""faster-whisper transcription (audio decoded by ffmpeg, never PyAV)."""
import gc
import os
import threading
from dataclasses import dataclass
from typing import Callable

import numpy as np

from . import audio as audio_mod
from .sysmem import available_mb
from .winenv import prepare_cuda_dlls

MODEL_NAME = "large-v3"
SR = 16000
# faster-whisper builds the spectrogram of the whole input at once (complex128, ~1.2GB per hour),
# so long recordings are transcribed in windows cut at quiet points.
WINDOW_SEC = 600
CUT_SEARCH_SEC = 20
# Measured peak RSS while loading large-v3 on CPU: float32 ~13GB, int16 ~7GB, int8 ~6GB.
# int8 occasionally mixes English words into Mandarin output, so it is only a fallback.
CPU_DEFAULT = "int16"
CPU_NEEDS_MB = {"float32": 13000, "int16": 7000, "int8": 6000}

_lock = threading.Lock()


@dataclass
class Segment:
    start: float
    end: float
    text: str


def _is_cuda_error(e: Exception) -> bool:
    msg = str(e).lower()
    return any(k in msg for k in ("cublas", "cudnn", "cuda", ".dll", "libcu"))


def _is_memory_error(e: Exception) -> bool:
    if isinstance(e, MemoryError):
        return True
    msg = str(e).lower()
    return any(k in msg for k in ("bad_alloc", "out of memory", "unable to allocate", "cannot allocate"))


def _attempts() -> list[tuple[str, str]]:
    prepare_cuda_dlls()
    import ctranslate2

    try:
        has_cuda = ctranslate2.get_cuda_device_count() > 0
    except Exception:
        has_cuda = False
    override = os.environ.get("WHISPER_COMPUTE_TYPE", "").strip()
    attempts = [("cuda", override or "float16")] if has_cuda else []
    attempts.append(("cpu", override or CPU_DEFAULT))
    if not override:
        attempts.append(("cpu", "int8"))
    return attempts


def transcribe(path: str, language: str | None, initial_prompt_for: Callable[[str], str | None],
               progress: Callable[[float, str], None], log: Callable[[str], None]) -> tuple[str, list[Segment]]:
    """language: 'zh' | 'en' | None (auto). Returns (language, segments)."""
    progress(0.0, "用 ffmpeg 解碼音訊（16kHz 單聲道）")
    audio = audio_mod.decode_for_whisper(path)

    with _lock:
        attempts = _attempts()
        last_err: Exception | None = None
        for i, (device, compute_type) in enumerate(attempts):
            # the loop only moves past the CPU default (to int8) after a memory error
            nxt = attempts[i + 1] if i + 1 < len(attempts) else None
            free = available_mb()
            need = CPU_NEEDS_MB.get(compute_type)
            if device == "cpu" and free and need and free < need:
                log(f"可用記憶體約 {free / 1024:.1f}GB，{compute_type} 大約要 {need / 1024:.0f}GB，"
                    "可能會唔夠。建議先關閉其他程式。")
            model = None
            try:
                progress(0.01, f"載入 Whisper {MODEL_NAME}（{device}/{compute_type}）")
                log(f"載入 Whisper {MODEL_NAME}（{device}/{compute_type}），首次使用要下載約 3GB…")
                from faster_whisper import WhisperModel

                model = WhisperModel(MODEL_NAME, device=device, compute_type=compute_type)
                return _transcribe(audio, language, initial_prompt_for, progress, model,
                                   f"{device}/{compute_type}", log)
            except Exception as e:
                last_err = e
                if device == "cuda" and _is_cuda_error(e):
                    log(f"GPU 唔用得（{str(e)[:120]}），改用 CPU。"
                        "如要用 GPU，可執行 pip install -r requirements-gpu.txt")
                    continue
                if _is_memory_error(e) and nxt and nxt[1] != compute_type:
                    log(f"記憶體不足（{device}/{compute_type}），釋放記憶體後改用 {nxt[0]}/{nxt[1]} 再試。"
                        + ("int8 聽寫質素可能較差，請留意原文稿。" if nxt[1] == "int8" else ""))
                    continue
                break
            finally:
                del model
                gc.collect()

        if last_err is not None and _is_memory_error(last_err):
            raise RuntimeError(
                f"記憶體不足，Whisper {MODEL_NAME} 冇辦法完成聽寫（{str(last_err)[:120]}）。"
                "CPU 聽寫大約需要 6–7GB 可用記憶體：請關閉其他程式（例如瀏覽器分頁、其他大型軟件）後撳「再試」。"
                "如果部電腦得 8GB 或以下記憶體，可以考慮改用文字模式。") from last_err
        raise last_err if last_err else RuntimeError("聽寫失敗")


def _windows(audio: np.ndarray) -> list[tuple[int, int]]:
    total = audio.size
    win, search, frame = WINDOW_SEC * SR, CUT_SEARCH_SEC * SR, SR // 10
    bounds, start = [], 0
    while total - start > win + search:
        lo, hi = start + win - search, start + win
        frames = audio[lo:hi][: (hi - lo) // frame * frame].reshape(-1, frame)
        quietest = int(np.argmin(np.sqrt((frames ** 2).mean(axis=1))))
        cut = lo + quietest * frame + frame // 2
        bounds.append((start, cut))
        start = cut
    bounds.append((start, total))
    return bounds


def _transcribe(audio, language, initial_prompt_for, progress, model, desc, log):
    total = audio.size / SR
    windows = _windows(audio)
    if language is None:
        progress(0.02, "自動判斷語言")
        lang, prob, _ = model.detect_language(audio[: 30 * SR])
        log(f"偵測到語言：{lang}（{prob:.0%}）")
        if lang not in ("zh", "yue", "en"):
            raise RuntimeError(f"偵測到嘅語言係「{lang}」，唔係普通話或英文。請手動揀原文語言再試。")
        language = "en" if lang == "en" else "zh"

    if len(windows) > 1:
        log(f"音訊較長，分 {len(windows)} 節聽寫以節省記憶體。")
    progress(0.03, f"聽寫中（language={language}，{desc}）")
    segments = []
    for a, b in windows:
        offset = a / SR
        seg_iter, _info = model.transcribe(
            audio[a:b], language=language, beam_size=5, vad_filter=True,
            # conditioning keeps the punctuated prompt style beyond the first 30 s window
            initial_prompt=initial_prompt_for(language), condition_on_previous_text=True)
        for s in seg_iter:
            text = s.text.strip()
            if text:
                segments.append(Segment(round(offset + s.start, 2), round(offset + s.end, 2), text))
            done = offset + s.end
            progress(min(0.99, 0.03 + 0.96 * done / max(total, 0.1)), f"聽寫中 {_fmt(done)} / {_fmt(total)}")
    if not segments:
        raise RuntimeError("聽寫唔到任何內容，請檢查音訊係咪有人聲。")
    return language, segments


def _fmt(sec: float) -> str:
    sec = int(sec)
    return f"{sec // 60}:{sec % 60:02d}"
