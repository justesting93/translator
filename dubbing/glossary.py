"""User-editable glossary (glossary.txt): proper nouns kept exact + known ASR misspellings."""
import os
import re
from dataclasses import dataclass, field

import opencc

_s2t = opencc.OpenCC("s2hk")
_t2s = opencc.OpenCC("t2s")

GLOSSARY_PATH = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "glossary.txt")
_CJK = re.compile(r"[\u3400-\u9fff]")


def _trad(text: str) -> str:
    """Convert only text written in simplified characters; keep traditional entries exactly as typed."""
    return text if _t2s.convert(text) != text else _s2t.convert(text)


@dataclass
class Glossary:
    terms: list[str] = field(default_factory=list)                      # correct CJK terms (traditional)
    zh_fixes: list[tuple[str, str]] = field(default_factory=list)       # (wrong, correct) CJK
    en_terms: list[tuple[re.Pattern, str]] = field(default_factory=list)  # English phrase -> CJK term

    def whisper_prompt(self, language: str) -> str | None:
        if language == "zh":
            terms = "、".join(_t2s.convert(t) for t in self.terms[:40])
            return "以下是普通话讲座的逐字稿，每句都有标点符号。" + (f"内容涉及：{terms}。" if terms else "")
        return None

    def fix_asr(self, text: str) -> str:
        simplified = _s2t.convert(text) != text
        for wrong, right in self.zh_fixes:
            target = _t2s.convert(right) if simplified else right
            for form in {wrong, _t2s.convert(wrong), _s2t.convert(wrong)}:
                if form and form != target:
                    text = text.replace(form, target)
        return text

    def pre_translate_en(self, text: str) -> str:
        for pattern, term in self.en_terms:
            text = pattern.sub(term, text)
        return text

    def restore_terms(self, cantonese: str) -> str:
        """Put glossary terms back in their exact form when the output has them in simplified or
        variant characters (e.g. 五蕴 / 五藴 -> 五蘊)."""
        simp = _t2s.convert(cantonese)
        if len(simp) != len(cantonese):
            return cantonese
        chars = list(cantonese)
        for term in self.terms:
            key = _t2s.convert(term)
            if len(key) != len(term):
                continue
            start = simp.find(key)
            while start != -1:
                chars[start:start + len(term)] = term
                start = simp.find(key, start + len(term))
        return "".join(chars)


def load(path: str = GLOSSARY_PATH) -> Glossary:
    g = Glossary()
    if not os.path.exists(path):
        return g
    with open(path, encoding="utf-8-sig") as f:
        for raw in f:
            line = raw.split("#", 1)[0].strip()
            if not line:
                continue
            if "=>" in line:
                left, right = (s.strip() for s in line.split("=>", 1))
                right = _trad(right)
                for wrong in filter(None, (w.strip() for w in left.split("|"))):
                    if _CJK.search(wrong):
                        g.zh_fixes.append((wrong, right))
                    else:
                        g.en_terms.append((re.compile(r"\b" + re.escape(wrong) + r"\b", re.I), right))
                if _CJK.search(right) and right not in g.terms:
                    g.terms.append(right)
            else:
                term = _trad(line)
                if term not in g.terms:
                    g.terms.append(term)
    # longer misspellings first so that overlapping fixes don't clobber each other
    g.zh_fixes.sort(key=lambda p: -len(p[0]))
    g.en_terms.sort(key=lambda p: -len(p[0].pattern))
    return g
