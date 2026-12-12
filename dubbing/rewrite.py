"""Rewrite Mandarin / English into spoken Cantonese (Traditional Chinese).

Backends, tried in order:
  1. LLM (optional): any OpenAI-compatible chat endpoint, e.g. a local Ollama.
     Set LLM_BASE_URL (e.g. http://localhost:11434/v1), LLM_MODEL, and optionally LLM_API_KEY.
  2. Google Translate's Cantonese (yue) target via the keyless web endpoint.
  3. Offline rules (Mandarin only) if the network is unavailable.
"""
import json
import os
import re
import shutil
import subprocess
import time
import urllib.parse
import urllib.request
from typing import Callable

import opencc

from .asr import Segment
from .glossary import Glossary

_s2hk = opencc.OpenCC("s2hk")
_SENT_END = "。！？!?；;…"
_PUNCT = set("，。！？!?；;：:、,.…「」『』“”‘’\"'（）()《》〈〉—-～~ \t")
_CJK_OR_ALNUM = re.compile(r"[\u3400-\u9fffA-Za-z0-9]")


# ---------------------------------------------------------------- paragraphs

_ZH_PUNCT = str.maketrans({",": "，", "?": "？", "!": "！", ":": "：", ";": "；"})


def _since_sentence_end(text: str) -> int:
    idx = max(text.rfind(c) for c in _SENT_END)
    return len(text) - idx - 1


def paragraphs_from_segments(segments: list[Segment], language: str) -> list[str]:
    """Join Whisper segments into paragraphs, adding punctuation where Whisper left none.
    Whisper's timestamps are often contiguous, so sentence breaks fall back to length and
    question particles rather than pauses."""
    paras, cur = [], ""
    for i, seg in enumerate(segments):
        text = seg.text.strip()
        gap_after = segments[i + 1].start - seg.end if i + 1 < len(segments) else 99
        if language == "zh":
            text = re.sub(r"(?<=[\u3400-\u9fff])[,?!:;]|[,?!:;](?=[\u3400-\u9fff])",
                          lambda m: m.group(0).translate(_ZH_PUNCT), text)
            if text[-1] not in _SENT_END + "，、：」』”":
                if text[-1] in "吗嗎":
                    text += "？"
                elif gap_after >= 0.6 or (_since_sentence_end(cur + text) >= 28 and len(text) > 3):
                    text += "？" if text[-1] == "呢" else "。"
                else:
                    text += "，"
            cur += text
        else:
            if text[-1] not in ".!?;:,":
                text += "." if gap_after >= 0.6 else ","
            cur += (" " if cur else "") + text
        ends_sentence = cur[-1] in _SENT_END + ".!?"
        if ends_sentence and (gap_after >= 1.5 or len(cur) >= (220 if language == "zh" else 600)):
            paras.append(cur)
            cur = ""
    if cur:
        paras.append(cur)
    return paras


def paragraphs_from_text(text: str) -> list[str]:
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    blocks = [b.strip() for b in re.split(r"\n\s*\n", text) if b.strip()]
    if len(blocks) == 1:
        blocks = [b.strip() for b in text.split("\n") if b.strip()]
    return [re.sub(r"\s*\n\s*", " ", b) for b in blocks]


# ---------------------------------------------------------------- backends

class RewriteError(RuntimeError):
    pass


def _http_post(url: str, data: bytes, headers: dict, timeout: float = 60) -> bytes:
    req = urllib.request.Request(url, data=data, headers=headers, method="POST")
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.read()


def _google_request(text: str, source: str) -> str:
    params = {"client": "gtx", "sl": "zh-CN" if source == "zh" else "en", "tl": "yue", "dt": "t"}
    url = "https://translate.googleapis.com/translate_a/single?" + urllib.parse.urlencode(params)
    body = urllib.parse.urlencode({"q": text}).encode("utf-8")
    try:
        raw = _http_post(url, body, {"User-Agent": "Mozilla/5.0",
                                     "Content-Type": "application/x-www-form-urlencoded;charset=UTF-8"}, 30)
    except Exception as first_err:
        # Some networks rate-limit Python's HTTP/1.1 client but not curl (HTTP/2).
        curl = shutil.which("curl")
        if not curl:
            raise first_err
        proc = subprocess.run([curl, "-s", "-f", "-m", "30", url, "--data-urlencode", "q@-"],
                              input=text.encode("utf-8"), stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        if proc.returncode != 0:
            raise RewriteError(f"翻譯服務請求失敗：{first_err}；curl 退出碼 {proc.returncode}")
        raw = proc.stdout
    data = json.loads(raw.decode("utf-8"))
    return "".join(part[0] for part in data[0] if part and part[0])


def _source_sentences(paragraph: str, source: str) -> list[str]:
    if source == "en":
        return [s for s in re.split(r"(?<=[.!?])[\"”’)]*\s+(?=[\"“(A-Z0-9])", paragraph) if s.strip()]
    return split_sentences(paragraph, max_len=90)


def _google_rewrite(paragraphs: list[str], source: str, progress: Callable[[int, int], None]) -> list[str]:
    # One sentence per line: long run-on inputs make the translator silently drop clauses.
    lines, owner = [], []
    for pi, p in enumerate(paragraphs):
        for s in _source_sentences(p, source):
            lines.append(s.replace("\n", " "))
            owner.append(pi)
    batches, cur = [], []
    for i, line in enumerate(lines):
        if cur and sum(len(lines[j]) + 1 for j in cur) + len(line) > 1800:
            batches.append(cur)
            cur = []
        cur.append(i)
    if cur:
        batches.append(cur)

    translated = [""] * len(lines)
    for bi, batch in enumerate(batches):
        result = _retry(lambda: _google_request("\n".join(lines[j] for j in batch), source))
        parts = [l.strip() for l in result.split("\n")]
        if len(parts) != len(batch):  # line breaks lost: translate one by one
            parts = [_retry(lambda j=j: _google_request(lines[j], source)).strip() for j in batch]
        for j, t in zip(batch, parts):
            translated[j] = t
        progress(min(len(paragraphs), owner[batch[-1]] + 1) if bi < len(batches) - 1 else len(paragraphs),
                 len(paragraphs))

    out = [""] * len(paragraphs)
    for j, t in enumerate(translated):
        out[owner[j]] += t if source == "zh" or not out[owner[j]] else " " + t
    return out


LLM_PROMPT = """你係香港資深粵語配音稿編輯。將用戶畀你嘅{src}內容改寫成香港人日常講嘅口語粵語，用繁體中文。
規則：
- 意思要忠於原文，保留所有例子、數字、引用，唔好刪內容，唔好加原文冇嘅評論或者解釋。
- 唔好逐字將「的」換成「嘅」，要按粵語講法重組語序同用字，例如：嘅、喺、咗、唔、冇、佢、呢、係、同、畀、入面、而家、點解、咩、噉、啲。
- 書面語要換成口語：什麼→咩，為什麼→點解，沒有→冇，在→喺，了→咗，這→呢，那→嗰，他/她→佢，我們→我哋。
- 專有名詞、佛學術語、人名、經名要準確，例如：{terms}。如果原文似係語音辨識錯字，改返正確寫法。
- 只輸出改寫後嘅粵語稿，唔好加標題、引號或者說明。"""


def _llm_config():
    base = os.environ.get("LLM_BASE_URL", "").strip()
    model = os.environ.get("LLM_MODEL", "").strip()
    if not base or not model:
        return None
    return base.rstrip("/"), model, os.environ.get("LLM_API_KEY", "").strip()


def _llm_rewrite(paragraphs: list[str], source: str, glossary: Glossary,
                 progress: Callable[[int, int], None]) -> list[str]:
    base, model, key = _llm_config()
    system = LLM_PROMPT.format(src="普通話" if source == "zh" else "英文",
                               terms="、".join(glossary.terms[:30]) or "教誨、五蘊、阿賴耶識、緣起性空")
    headers = {"Content-Type": "application/json"}
    if key:
        headers["Authorization"] = f"Bearer {key}"
    out = []
    for i, p in enumerate(paragraphs):
        body = json.dumps({"model": model, "temperature": 0.3, "messages": [
            {"role": "system", "content": system}, {"role": "user", "content": p}]}).encode("utf-8")
        raw = _retry(lambda: _http_post(base + "/chat/completions", body, headers, 180))
        text = json.loads(raw.decode("utf-8"))["choices"][0]["message"]["content"]
        text = re.sub(r"<think>.*?</think>", "", text, flags=re.S).strip()
        out.append(" ".join(text.split("\n")))
        progress(i + 1, len(paragraphs))
    return out


# ---------------------------------------------------------------- rules

# (pattern, replacement); applied in order on Traditional text with protected words masked
_RULES = [
    (r"為什麼|為甚麼", "點解"), (r"什麼|甚麼", "咩"), (r"怎麼樣|怎樣", "點樣"), (r"怎麼", "點"),
    (r"沒有", "冇"), (r"沒", "冇"), (r"這些", "呢啲"), (r"那些", "嗰啲"),
    (r"這裏|這裡|這兒", "呢度"), (r"那裏|那裡|那兒", "嗰度"), (r"哪裏|哪裡|哪兒", "邊度"),
    (r"這樣|那樣", "噉樣"), (r"這麼|那麼", "咁"), (r"這個", "呢個"), (r"那個", "嗰個"),
    (r"這", "呢"), (r"那", "嗰"), (r"哪", "邊"), (r"誰", "邊個"),
    (r"他們|她們|它們", "佢哋"), (r"我們|咱們", "我哋"), (r"你們", "你哋"), (r"(?<!其)[他她它]", "佢"),
    (r"的時候", "嘅時候"), (r"現在", "而家"), (r"東西", "嘢"), (r"裏面|裡面", "入面"),
    (r"不要", "唔好"), (r"是否", "係咪"), (r"不是", "唔係"), (r"不", "唔"), (r"是", "係"),
    (r"了([。！？!?，,])", r"喇\1"), (r"了", "咗"), (r"的", "嘅"), (r"在", "喺"),
    (r"給", "畀"), (r"跟", "同"), (r"(?<![溫平])和(?![尚平諧])", "同"),
    (r"看", "睇"), (r"說|説", "講"), (r"吃", "食"), (r"喝", "飲"), (r"很|非常", "好"),
    (r"還", "仲"), (r"嗎", "呀"), (r"呢個呢", "呢個"), (r"來", "嚟"),
]
_PROTECT = ["不過", "不斷", "不僅", "不但", "不得不", "不可思議", "不二", "目的", "的確", "了解", "了知",
            "了不起", "為了", "除了", "了脫", "存在", "自在", "實在", "內在", "外在", "在於", "所在",
            "於是", "還是", "看法", "小說", "學說", "說法", "據說", "其他", "其它", "和尚", "和平",
            "和諧", "溫和", "未來", "原來", "本來", "後來", "將來", "如來", "來自", "來源", "往來"]


def rule_rewrite(text: str, glossary: Glossary) -> str:
    text = _s2hk.convert(text)
    masks = {}

    def mask(word):
        nonlocal text
        if word in text:
            token = f"\uE000{len(masks)}\uE001"
            masks[token] = word
            text = text.replace(word, token)

    for w in sorted(set(glossary.terms), key=len, reverse=True):
        mask(w)
    for w in _PROTECT:
        mask(w)
        mask(_s2hk.convert(w))
    for pattern, repl in _RULES:
        text = re.sub(pattern, repl, text)
    for token, word in masks.items():
        text = text.replace(token, word)
    return text


_POLISH = [
    (r"為什麼|為甚麼", "點解"), (r"什麼|甚麼", "咩"), (r"沒有", "冇"), (r"我們", "我哋"),
    (r"你們", "你哋"), (r"他們|她們", "佢哋"), (r"這個", "呢個"), (r"那個", "嗰個"),
    (r"這些", "呢啲"), (r"那些", "嗰啲"), (r"執住於", "執住"), (r"(\d) +%", r"\1%"),
    (r"把(?=[佢我你呢嗰])", "將"),
]


def polish(text: str, glossary: Glossary) -> str:
    """Safe clean-up applied to every backend's output."""
    text = _s2hk.convert(text)
    masks = {}
    for i, w in enumerate(sorted(set(glossary.terms), key=len, reverse=True)):
        if w in text:
            token = f"\uE000{i}\uE001"
            masks[token] = w
            text = text.replace(w, token)
    for pattern, repl in _POLISH:
        text = re.sub(pattern, repl, text)
    for token, word in masks.items():
        text = text.replace(token, word)
    text = re.sub(r"\s+", " ", text).strip()
    text = re.sub(r"(?<=[\u3400-\u9fff，。！？；：、]) (?=[\u3400-\u9fff，。！？；：、])", "", text)
    text = re.sub(r"(?<=[，。！？；：、「」]) | (?=[，。！？；：、「」])", "", text)
    return glossary.restore_terms(text.replace("藴", "蘊"))


# ---------------------------------------------------------------- driver

def rewrite(paragraphs: list[str], source: str, glossary: Glossary,
            progress: Callable[[int, int, str], None], log: Callable[[str], None]) -> tuple[list[str], str]:
    """Returns (cantonese paragraphs, backend description)."""
    if source == "en":
        prepared = [glossary.pre_translate_en(p) for p in paragraphs]
    else:
        prepared = [glossary.fix_asr(p) for p in paragraphs]

    result, backend = None, ""
    if _llm_config():
        backend = f"LLM（{_llm_config()[1]}）"
        try:
            result = _llm_rewrite(prepared, source, glossary, lambda d, t: progress(d, t, backend))
        except Exception as e:
            log(f"LLM 改寫失敗，改用 Google 粵語翻譯：{e}")
            result = None
    if result is None:
        backend = "Google 粵語翻譯（yue）"
        try:
            result = _google_rewrite(prepared, source, lambda d, t: progress(d, t, backend))
        except Exception as e:
            if source != "zh":
                raise RewriteError(f"改寫粵語失敗（英文原文需要網絡翻譯服務）：{e}") from e
            log(f"Google 粵語翻譯失敗，改用離線規則：{e}")
            backend = "離線規則（質素較低）"
            result = [rule_rewrite(p, glossary) for p in prepared]
            progress(len(prepared), len(prepared), backend)

    return [polish(c, glossary) for c in result], backend


def _retry(fn, attempts: int = 4, base_delay: float = 2.0):
    for i in range(attempts):
        try:
            return fn()
        except Exception:
            if i == attempts - 1:
                raise
            time.sleep(base_delay * (2 ** i))


# ---------------------------------------------------------------- sentences

def _meaningful(s: str) -> int:
    return len(_CJK_OR_ALNUM.findall(s))


def split_sentences(paragraph: str, max_len: int = 180) -> list[str]:
    """Split on sentence-ending punctuation (closing quotes stay attached), then merge fragments
    that are only quotes/punctuation or too short into the previous sentence."""
    parts = re.findall(r"[^。！？!?；;…]+[。！？!?；;…]*[」』”’\"）)]*|[。！？!?；;…]+[」』”’\"）)]*", paragraph)
    out = []
    for p in (x.strip() for x in parts):
        if not p:
            continue
        if out and _meaningful(p) < 2:
            out[-1] += p
        else:
            out.append(p)
    if len(out) > 1 and _meaningful(out[0]) < 2:
        out[1] = out[0] + out[1]
        out.pop(0)
    # very long sentences: split further at commas so each TTS request stays small
    final = []
    for s in out:
        while len(s) > max_len:
            cut = max(s.rfind(c, 0, max_len) for c in "，,、：:")
            if cut < max_len // 4:
                cut = max_len
            final.append(s[:cut + 1].strip())
            s = s[cut + 1:].strip()
        if s:
            if final and _meaningful(s) < 2:
                final[-1] += s
            else:
                final.append(s)
    return final
