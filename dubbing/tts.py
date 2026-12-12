"""edge-tts Cantonese synthesis, one file per segment, resumable."""
import asyncio
import hashlib
import os
from dataclasses import dataclass
from typing import Callable

import edge_tts

VOICES = {
    "WanLung": ("zh-HK-WanLungNeural", "雲龍（男聲）"),
    "HiuMaan": ("zh-HK-HiuMaanNeural", "曉曼（女聲）"),
    "HiuGaai": ("zh-HK-HiuGaaiNeural", "曉佳（女聲）"),
}

# One TTS request per sentence: edge-tts' own pause at a full stop (~0.6-1s) would otherwise
# override these gaps.
TONES = {
    "narration": {"label": "旁白", "rate": "-8%", "pitch": "+0Hz",
                  "sentence_gap": 0.28, "paragraph_gap": 0.28},
    "lecture": {"label": "教授授課", "rate": "-16%", "pitch": "-2Hz",
                "sentence_gap": 0.42, "paragraph_gap": 0.78},
}

MIN_BYTES = 2000
CONCURRENCY = 2
ATTEMPTS = 5


@dataclass
class Piece:
    text: str
    gap_after: float
    path: str = ""


def plan(paragraph_sentences: list[list[str]], tone: str, voice_id: str, seg_dir: str) -> list[Piece]:
    t = TONES[tone]
    voice = VOICES[voice_id][0]
    pieces: list[Piece] = []
    for sentences in paragraph_sentences:
        for i, s in enumerate(sentences):
            gap = t["paragraph_gap"] if i == len(sentences) - 1 else t["sentence_gap"]
            pieces.append(Piece(s, gap))
    if pieces:
        pieces[-1].gap_after = 0.0
    for p in pieces:
        key = f"{voice}|{t['rate']}|{t['pitch']}|{p.text}".encode("utf-8")
        p.path = os.path.join(seg_dir, hashlib.sha1(key).hexdigest()[:16] + ".mp3")
    return pieces


def is_done(path: str) -> bool:
    return os.path.exists(path) and os.path.getsize(path) >= MIN_BYTES


async def _synth_one(piece: Piece, voice: str, rate: str, pitch: str, log: Callable[[str], None]):
    tmp = piece.path + ".part"
    last = None
    for attempt in range(1, ATTEMPTS + 1):
        try:
            await edge_tts.Communicate(piece.text, voice, rate=rate, pitch=pitch).save(tmp)
            if os.path.getsize(tmp) < MIN_BYTES:
                raise RuntimeError(f"返嚟嘅音訊太細（{os.path.getsize(tmp)} bytes）")
            os.replace(tmp, piece.path)
            return
        except Exception as e:
            last = e
            if attempt < ATTEMPTS:
                log(f"配音請求失敗（第 {attempt} 次）：{type(e).__name__} {str(e)[:100]}，稍後重試…")
                await asyncio.sleep(min(2 ** attempt, 20))
    if os.path.exists(tmp):
        os.remove(tmp)
    raise RuntimeError(f"配音服務連續 {ATTEMPTS} 次失敗（「{piece.text[:30]}…」）：{type(last).__name__} {str(last)[:160]}")


def synthesize(pieces: list[Piece], tone: str, voice_id: str,
               progress: Callable[[int, int], None], log: Callable[[str], None]) -> None:
    t = TONES[tone]
    voice = VOICES[voice_id][0]
    todo = [p for p in pieces if not is_done(p.path)]
    done = len(pieces) - len(todo)
    if done:
        log(f"已有 {done} 段配音，跳過唔再生成。")
    progress(done, len(pieces))

    async def run():
        sem = asyncio.Semaphore(CONCURRENCY)
        errors = []

        async def worker(p: Piece):
            nonlocal done
            async with sem:
                if errors:
                    return
                try:
                    await _synth_one(p, voice, t["rate"], t["pitch"], log)
                except Exception as e:
                    errors.append(e)
                    return
                done += 1
                progress(done, len(pieces))

        await asyncio.gather(*(worker(p) for p in todo))
        if errors:
            raise errors[0]

    asyncio.run(run())
