"""faster-whisper transcription (audio decoded by ffmpeg, never PyAV)."""
import os
import threading
from dataclasses import dataclass
from typing import Callable

from . import audio as audio_mod
from .winenv import prepare_cuda_dlls

MODEL_NAME = "large-v3"
_model = None
_model_desc = ""
_lock = threading.Lock()


@dataclass
class Segment:
    start: float
    end: float
    text: str


def _load_model(log: Callable[[str], None], force_cpu: bool = False):
    global _model, _model_desc
    with _lock:
        if _model is not None and not (force_cpu and _model_desc.startswith("cuda")):
            return _model
        _model = None
        prepare_cuda_dlls()
        import ctranslate2
        from faster_whisper import WhisperModel

        try:
            has_cuda = not force_cpu and ctranslate2.get_cuda_device_count() > 0
        except Exception:
            has_cuda = False
        override = os.environ.get("WHISPER_COMPUTE_TYPE", "").strip()
        attempts = [("cuda", override or "float16")] if has_cuda else []
        # int8 on CPU produced garbled hallucinations with CTranslate2 4.9 on some CPUs; float32 is
        # slower and needs ~6GB RAM but is reliable.
        attempts.append(("cpu", override or "float32"))
        last_err = None
        for device, compute_type in attempts:
            log(f"載入 Whisper {MODEL_NAME}（{device}/{compute_type}），首次使用要下載約 3GB…")
            try:
                _model = WhisperModel(MODEL_NAME, device=device, compute_type=compute_type)
                _model_desc = f"{device}/{compute_type}"
                return _model
            except Exception as e:
                last_err = e
                log(f"{device} 載入失敗：{e}")
                if device == "cuda":
                    log("提示：GPU 需要 CUDA 12 程式庫，可執行 pip install -r requirements-gpu.txt")
        raise RuntimeError(f"載入 Whisper 模型失敗：{last_err}")


def _is_cuda_error(e: Exception) -> bool:
    msg = str(e).lower()
    return any(k in msg for k in ("cublas", "cudnn", "cuda", ".dll", "libcu"))


def transcribe(path: str, language: str | None, initial_prompt_for: Callable[[str], str | None],
               progress: Callable[[float, str], None], log: Callable[[str], None]) -> tuple[str, list[Segment]]:
    """language: 'zh' | 'en' | None (auto). Returns (language, segments)."""
    progress(0.0, "用 ffmpeg 解碼音訊（16kHz 單聲道）")
    audio = audio_mod.decode_for_whisper(path)
    try:
        return _transcribe(audio, language, initial_prompt_for, progress, _load_model(log), log)
    except Exception as e:
        # A missing cublas64_12.dll / cuDNN usually only surfaces at the first inference.
        if not (_model_desc.startswith("cuda") and _is_cuda_error(e)):
            raise
        log(f"GPU 聽寫失敗（{e}），改用 CPU 重新聽寫。")
        return _transcribe(audio, language, initial_prompt_for, progress, _load_model(log, force_cpu=True), log)


def _transcribe(audio, language, initial_prompt_for, progress, model, log):
    total = audio.size / 16000
    if language is None:
        progress(0.02, "自動判斷語言")
        lang, prob, _ = model.detect_language(audio)
        log(f"偵測到語言：{lang}（{prob:.0%}）")
        if lang not in ("zh", "yue", "en"):
            raise RuntimeError(f"偵測到嘅語言係「{lang}」，唔係普通話或英文。請手動揀原文語言再試。")
        language = "en" if lang == "en" else "zh"

    progress(0.03, f"聽寫中（language={language}，{_model_desc}）")
    seg_iter, _info = model.transcribe(
        audio, language=language, beam_size=5, vad_filter=True,
        # conditioning keeps the punctuated prompt style beyond the first 30 s window
        initial_prompt=initial_prompt_for(language), condition_on_previous_text=True)
    segments = []
    for s in seg_iter:
        text = s.text.strip()
        if text:
            segments.append(Segment(round(s.start, 2), round(s.end, 2), text))
        progress(min(0.99, 0.03 + 0.96 * s.end / max(total, 0.1)),
                 f"聽寫中 {_fmt(s.end)} / {_fmt(total)}")
    if not segments:
        raise RuntimeError("聽寫唔到任何內容，請檢查音訊係咪有人聲。")
    return language, segments


def _fmt(sec: float) -> str:
    sec = int(sec)
    return f"{sec // 60}:{sec % 60:02d}"
