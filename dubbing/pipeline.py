"""Background dubbing jobs: 聽寫 → 改寫粵語 → 合成語音 → 接合. Every step's output is saved so a
retry resumes where the previous run stopped."""
import json
import os
import queue
import re
import threading
import time
import traceback
import uuid
from dataclasses import asdict

from . import asr, audio, glossary, rewrite, tts

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUTPUT_DIR = os.path.join(ROOT, "output")

STEPS = [("asr", "聽寫"), ("rewrite", "改寫粵語"), ("tts", "合成語音"), ("concat", "接合")]
LANGS = {"auto": "自動判斷", "zh": "普通話", "en": "英文"}


def safe_filename(name: str) -> str:
    name = re.sub(r'[\\/:*?"<>|\x00-\x1f]', "_", (name or "").strip()) or "粵語配音.mp3"
    if not name.lower().endswith(".mp3"):
        name += ".mp3"
    return name[:120]


class Job:
    def __init__(self, job_id: str, folder: str, params: dict):
        self.id = job_id
        self.folder = folder
        self.params = params
        self.lock = threading.Lock()
        self.status = "queued"
        self.steps = {k: "pending" for k, _ in STEPS}
        if params["mode"] == "text":
            self.steps["asr"] = "skipped"
        self.step = None
        self.step_progress = 0.0
        self.detail = "排隊中…"
        self.logs: list[str] = []
        self.error = None
        self.started_at = None
        self.finished_at = None
        self.source_text = ""
        self.cantonese_text = ""
        self.segments_done = 0
        self.segments_total = 0
        self.result = None
        self.backend = ""

    # ------------------------------------------------------------ paths
    def path(self, *names: str) -> str:
        return os.path.join(self.folder, *names)

    def save_params(self):
        with open(self.path("job.json"), "w", encoding="utf-8") as f:
            json.dump(self.params, f, ensure_ascii=False, indent=2)

    # ------------------------------------------------------------ state
    def log(self, msg: str):
        line = time.strftime("%H:%M:%S ") + msg
        print(f"[{self.id}] {msg}", flush=True)
        with self.lock:
            self.logs.append(line)
            self.logs = self.logs[-200:]

    def set_progress(self, frac: float, detail: str | None = None):
        with self.lock:
            self.step_progress = max(0.0, min(1.0, frac))
            if detail:
                self.detail = detail

    def overall(self) -> float:
        weights = ({"asr": 0.45, "rewrite": 0.1, "tts": 0.4, "concat": 0.05} if self.params["mode"] == "audio"
                   else {"asr": 0.0, "rewrite": 0.15, "tts": 0.75, "concat": 0.1})
        total = 0.0
        for key, _ in STEPS:
            state = self.steps[key]
            if state in ("done", "skipped"):
                total += weights[key]
            elif key == self.step and state == "running":
                total += weights[key] * self.step_progress
        return round(min(total, 1.0), 4)

    def snapshot(self) -> dict:
        with self.lock:
            return {
                "id": self.id, "status": self.status, "step": self.step,
                "steps": [{"key": k, "label": label, "state": self.steps[k]} for k, label in STEPS],
                "step_progress": self.step_progress, "progress": self.overall(), "detail": self.detail,
                "logs": self.logs[-30:], "error": self.error, "params": self.params,
                "source_text": self.source_text, "cantonese_text": self.cantonese_text,
                "segments_done": self.segments_done, "segments_total": self.segments_total,
                "result": self.result, "backend": self.backend, "folder": self.folder,
                "elapsed": round((self.finished_at or time.time()) - self.started_at, 1) if self.started_at else 0,
            }

    # ------------------------------------------------------------ run
    def run(self):
        with self.lock:
            self.status = "running"
            self.error = None
            self.result = None
            self.started_at = time.time()
            self.finished_at = None
            for k in self.steps:
                if self.steps[k] in ("running", "error"):
                    self.steps[k] = "pending"
        try:
            paragraphs, language = self._step_asr()
            canto = self._step_rewrite(paragraphs, language)
            pieces = self._step_tts(canto)
            self._step_concat(pieces)
            with self.lock:
                self.status = "done"
                self.detail = "完成！"
        except Exception as e:
            traceback.print_exc()
            with self.lock:
                if self.step:
                    self.steps[self.step] = "error"
                self.status = "error"
                label = dict(STEPS).get(self.step, "")
                self.error = f"「{label}」步驟失敗：{e}"
                self.detail = "失敗，已完成嘅部分已保留，可以再試。"
            self.log(self.error)
        finally:
            self.finished_at = time.time()

    def _begin(self, key: str, detail: str):
        with self.lock:
            self.step = key
            self.steps[key] = "running"
            self.step_progress = 0.0
            self.detail = detail

    def _finish(self, key: str):
        with self.lock:
            self.steps[key] = "done"
            self.step_progress = 1.0

    def _step_asr(self) -> tuple[list[str], str]:
        p = self.params
        if p["mode"] == "text":
            language = p["language"]
            paragraphs = rewrite.paragraphs_from_text(p["text"])
            if not paragraphs:
                raise RuntimeError("文字內容係空嘅。")
            self.source_text = "\n\n".join(paragraphs)
            self._write("原文稿.txt", self.source_text)
            return paragraphs, language

        cache = self.path("transcript.json")
        if os.path.exists(cache):
            with open(cache, encoding="utf-8") as f:
                data = json.load(f)
            self.steps["asr"] = "done"
            self.log("已有聽寫結果，跳過聽寫。")
        else:
            self._begin("asr", "準備聽寫…")
            gl = glossary.load()
            lang_opt = None if p["language"] == "auto" else p["language"]
            language, segs = asr.transcribe(self.path(p["input_file"]), lang_opt, gl.whisper_prompt,
                                            lambda f, d: self.set_progress(f, d), self.log)
            fixed = [asr.Segment(s.start, s.end, gl.fix_asr(s.text)) for s in segs]
            data = {"language": language,
                    "raw_segments": [asdict(s) for s in segs],
                    "segments": [asdict(s) for s in fixed]}
            self._write("transcript.json", json.dumps(data, ensure_ascii=False, indent=2))
            self._write("原文時間戳.srt", _srt(fixed))
            self._finish("asr")
        segs = [asr.Segment(**s) for s in data["segments"]]
        paragraphs = rewrite.paragraphs_from_segments(segs, data["language"])
        self.source_text = "\n\n".join(paragraphs)
        self._write("原文稿.txt", self.source_text)
        return paragraphs, data["language"]

    def _step_rewrite(self, paragraphs: list[str], language: str) -> list[str]:
        cache = self.path("cantonese.json")
        if os.path.exists(cache):
            with open(cache, encoding="utf-8") as f:
                data = json.load(f)
            if data.get("source") == paragraphs or data.get("edited"):
                self.steps["rewrite"] = "done"
                self.backend = data.get("backend", "")
                self.cantonese_text = "\n\n".join(data["paragraphs"])
                self.log("已有粵語稿，跳過改寫。")
                return data["paragraphs"]
        self._begin("rewrite", "改寫成口語粵語…")
        canto, backend = rewrite.rewrite(
            paragraphs, language, glossary.load(),
            lambda d, t, b: self.set_progress(d / max(t, 1), f"改寫粵語 {d}/{t} 段（{b}）"), self.log)
        self.backend = backend
        self.cantonese_text = "\n\n".join(canto)
        self._write("cantonese.json", json.dumps(
            {"source": paragraphs, "paragraphs": canto, "backend": backend}, ensure_ascii=False, indent=2))
        self._write("粵語稿.txt", self.cantonese_text)
        self.log(f"改寫完成（{backend}）")
        self._finish("rewrite")
        return canto

    def _step_tts(self, canto: list[str]) -> list[tts.Piece]:
        tone, voice = self.params["tone"], self.params["voice"]
        os.makedirs(self.path("segments"), exist_ok=True)
        pieces = tts.plan([rewrite.split_sentences(p) for p in canto], tone, voice, self.path("segments"))
        if not pieces:
            raise RuntimeError("粵語稿係空嘅，冇嘢可以配音。")
        self._begin("tts", "合成語音…")
        with self.lock:
            self.segments_total = len(pieces)

        def prog(done, total):
            with self.lock:
                self.segments_done = done
            self.set_progress(done / total, f"合成語音 {done}/{total} 段"
                                            f"（{tts.VOICES[voice][1]}，{tts.TONES[tone]['label']}）")

        tts.synthesize(pieces, tone, voice, prog, self.log)
        self._finish("tts")
        return pieces

    def _step_concat(self, pieces: list[tts.Piece]):
        self._begin("concat", f"用 ffmpeg 接合 {len(pieces)} 段…")
        name = safe_filename(self.params["filename"])
        out = self.path(name)
        seconds = audio.concat_to_mp3([(p.path, p.gap_after) for p in pieces], out)
        with self.lock:
            self.result = {"filename": name, "duration": round(seconds, 1), "bytes": os.path.getsize(out),
                           "path": out, "version": int(time.time())}
        self.log(f"完成：{out}（{seconds:.1f} 秒）")
        self._finish("concat")

    def _write(self, name: str, content: str):
        tmp = self.path(name + ".tmp")
        with open(tmp, "w", encoding="utf-8", newline="\n") as f:
            f.write(content)
        os.replace(tmp, self.path(name))


def _srt(segs) -> str:
    def ts(t):
        ms = int(round(t * 1000))
        return f"{ms // 3600000:02d}:{ms // 60000 % 60:02d}:{ms // 1000 % 60:02d},{ms % 1000:03d}"
    return "\n".join(f"{i}\n{ts(s.start)} --> {ts(s.end)}\n{s.text}\n" for i, s in enumerate(segs, 1))


class JobManager:
    def __init__(self):
        os.makedirs(OUTPUT_DIR, exist_ok=True)
        self.jobs: dict[str, Job] = {}
        self.queue: "queue.Queue[Job]" = queue.Queue()
        threading.Thread(target=self._worker, daemon=True).start()

    def _worker(self):
        while True:
            job = self.queue.get()
            try:
                job.run()
            finally:
                self.queue.task_done()

    def create(self, params: dict, upload_path: str | None = None) -> Job:
        job_id = uuid.uuid4().hex[:8]
        folder = os.path.join(OUTPUT_DIR, time.strftime("%Y%m%d-%H%M%S") + "_" + job_id)
        os.makedirs(folder, exist_ok=True)
        if upload_path:
            ext = os.path.splitext(upload_path)[1].lower() or ".mp3"
            params["input_file"] = "input" + ext
            os.replace(upload_path, os.path.join(folder, params["input_file"]))
        job = Job(job_id, folder, params)
        job.save_params()
        self.jobs[job_id] = job
        self.queue.put(job)
        return job

    def get(self, job_id: str) -> Job | None:
        if job_id in self.jobs:
            return self.jobs[job_id]
        if not re.fullmatch(r"[0-9a-f]{8}", job_id):
            return None
        folders = [f for f in os.listdir(OUTPUT_DIR) if f.endswith("_" + job_id)]
        if not folders or not os.path.exists(os.path.join(OUTPUT_DIR, folders[0], "job.json")):
            return None
        return self._reload(job_id, os.path.join(OUTPUT_DIR, folders[0]))

    def _reload(self, job_id: str, folder: str) -> Job:
        """Rebuild a job from disk after the program restarted, so that it can be retried."""
        with open(os.path.join(folder, "job.json"), encoding="utf-8") as f:
            job = Job(job_id, folder, json.load(f))
        for name, attr in (("原文稿.txt", "source_text"), ("粵語稿.txt", "cantonese_text")):
            if os.path.exists(job.path(name)):
                with open(job.path(name), encoding="utf-8") as f:
                    setattr(job, attr, f.read())
        if os.path.exists(job.path("transcript.json")):
            job.steps["asr"] = "done"
        if os.path.exists(job.path("cantonese.json")):
            job.steps["rewrite"] = "done"
        out = job.path(safe_filename(job.params["filename"]))
        if os.path.exists(out):
            job.status = "done"
            job.detail = "完成！"
            job.steps = {k: ("skipped" if v == "skipped" else "done") for k, v in job.steps.items()}
            job.result = {"filename": os.path.basename(out), "duration": round(audio.duration(out), 1),
                          "bytes": os.path.getsize(out), "path": out, "version": int(os.path.getmtime(out))}
        else:
            job.status = "error"
            job.error = "程式重新啟動過，呢個工作未完成。撳「再試」會由中斷嘅地方繼續。"
            job.detail = "已中斷"
        self.jobs[job_id] = job
        return job

    def retry(self, job: Job, updates: dict) -> Job:
        if job.status in ("queued", "running"):
            raise RuntimeError("呢個工作仲做緊。")
        for key in ("tone", "voice", "filename"):
            if key in updates:
                job.params[key] = updates[key]
        if "cantonese_text" in updates:
            paras = rewrite.paragraphs_from_text(updates["cantonese_text"])
            if not paras:
                raise RuntimeError("粵語稿係空嘅。")
            job._write("cantonese.json", json.dumps(
                {"paragraphs": paras, "backend": job.backend + "（人手修改）", "edited": True},
                ensure_ascii=False, indent=2))
            job._write("粵語稿.txt", "\n\n".join(paras))
            job.cantonese_text = "\n\n".join(paras)
        job.save_params()
        with job.lock:
            job.status = "queued"
            job.detail = "排隊中…"
            job.error = None
            for k in job.steps:
                if job.steps[k] != "skipped":
                    job.steps[k] = "pending"
        self.queue.put(job)
        return job
