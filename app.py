"""粵語配音：本機網頁介面。執行 `python app.py`，瀏覽器會自動打開。"""
import argparse
import json
import mimetypes
import os
import re
import shutil
import socket
import sys
import threading
import urllib.parse
import uuid
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

for stream in (sys.stdout, sys.stderr):
    try:
        stream.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

from dubbing.winenv import prepare_cuda_dlls  # noqa: E402

prepare_cuda_dlls()  # must run before anything imports faster_whisper / ctranslate2

from dubbing import pipeline, rewrite, tts  # noqa: E402

ROOT = os.path.dirname(os.path.abspath(__file__))
STATIC = os.path.join(ROOT, "static")
UPLOAD_DIR = os.path.join(pipeline.OUTPUT_DIR, "_uploads")
AUDIO_EXTS = {".mp3", ".wav", ".m4a"}
MAX_UPLOAD = 2 * 1024 ** 3

manager: pipeline.JobManager


def options() -> dict:
    return {
        "languages": [{"id": k, "label": v} for k, v in pipeline.LANGS.items()],
        "tones": [{"id": k, "label": v["label"], "rate": v["rate"], "pitch": v["pitch"]} for k, v in tts.TONES.items()],
        "voices": [{"id": k, "label": v[1], "voice": v[0]} for k, v in tts.VOICES.items()],
        "default_filename": "粵語配音.mp3",
        "ffmpeg": bool(shutil.which("ffmpeg")),
        "rewriter": f"LLM（{rewrite._llm_config()[1]}）" if rewrite._llm_config() else "Google 粵語翻譯（yue）",
        "output_dir": pipeline.OUTPUT_DIR,
    }


class Handler(BaseHTTPRequestHandler):
    server_version = "CantoneseDub/1.0"

    def log_message(self, fmt, *args):
        path = getattr(self, "path", "")
        if "/api/jobs/" in path and getattr(self, "command", "") == "GET" and "audio" not in path:
            return  # progress polling is noisy
        sys.stderr.write("%s %s\n" % (self.address_string(), fmt % args))

    def do_HEAD(self):
        self._head_only = True
        try:
            self.do_GET()
        finally:
            self._head_only = False

    # ------------------------------------------------------------ helpers
    def _json(self, obj, status=200):
        body = json.dumps(obj, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        if not getattr(self, "_head_only", False):
            self.wfile.write(body)

    def _error(self, msg, status=400):
        self._json({"error": msg}, status)

    def _read_json(self) -> dict:
        n = int(self.headers.get("Content-Length") or 0)
        return json.loads(self.rfile.read(n).decode("utf-8")) if n else {}

    def _send_file(self, path, content_type, download_name=None):
        size = os.path.getsize(path)
        start, end = 0, size - 1
        rng = self.headers.get("Range")
        m = re.match(r"bytes=(\d*)-(\d*)", rng or "")
        if m and (m.group(1) or m.group(2)):
            if m.group(1):
                start = int(m.group(1))
                end = int(m.group(2)) if m.group(2) else size - 1
            else:
                start = max(0, size - int(m.group(2)))
            end = min(end, size - 1)
            self.send_response(206)
            self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
        else:
            self.send_response(200)
        self.send_header("Content-Type", content_type)
        self.send_header("Accept-Ranges", "bytes")
        self.send_header("Content-Length", str(end - start + 1))
        self.send_header("Cache-Control", "no-store")
        if download_name:
            quoted = urllib.parse.quote(download_name)
            self.send_header("Content-Disposition", f"attachment; filename=\"dub.mp3\"; filename*=UTF-8''{quoted}")
        self.end_headers()
        if getattr(self, "_head_only", False):
            return
        with open(path, "rb") as f:
            f.seek(start)
            remaining = end - start + 1
            while remaining > 0:
                chunk = f.read(min(65536, remaining))
                if not chunk:
                    break
                try:
                    self.wfile.write(chunk)
                except (BrokenPipeError, ConnectionResetError):
                    return
                remaining -= len(chunk)

    # ------------------------------------------------------------ routes
    def do_GET(self):
        path = urllib.parse.urlparse(self.path).path
        if path in ("/", "/index.html"):
            return self._send_file(os.path.join(STATIC, "index.html"), "text/html; charset=utf-8")
        if path.startswith("/static/"):
            full = os.path.normpath(os.path.join(STATIC, path[len("/static/"):]))
            if full.startswith(STATIC) and os.path.isfile(full):
                ctype = mimetypes.guess_type(full)[0] or "application/octet-stream"
                if ctype.startswith("text/") or ctype.endswith("javascript"):
                    ctype += "; charset=utf-8"
                return self._send_file(full, ctype)
            return self._error("找不到檔案", 404)
        if path == "/api/options":
            return self._json(options())
        m = re.fullmatch(r"/api/jobs/(\w+)(?:/(audio|download))?", path)
        if m:
            job = manager.get(m.group(1))
            if not job:
                return self._error("找不到呢個工作（可能程式已重新啟動）", 404)
            if not m.group(2):
                return self._json(job.snapshot())
            if not job.result or not os.path.exists(job.result["path"]):
                return self._error("成品未準備好", 404)
            name = job.result["filename"] if m.group(2) == "download" else None
            return self._send_file(job.result["path"], "audio/mpeg", name)
        self._error("找不到頁面", 404)

    def do_POST(self):
        path = urllib.parse.urlparse(self.path).path
        try:
            if path == "/api/upload":
                return self._upload()
            if path == "/api/jobs":
                return self._create_job()
            m = re.fullmatch(r"/api/jobs/(\w+)/retry", path)
            if m:
                job = manager.get(m.group(1))
                if not job:
                    return self._error("找不到呢個工作", 404)
                body = self._read_json()
                updates = {k: body[k] for k in ("tone", "voice", "filename", "cantonese_text") if k in body}
                if updates.get("tone") not in (None, *tts.TONES) or updates.get("voice") not in (None, *tts.VOICES):
                    return self._error("語氣或聲線選項無效")
                manager.retry(job, updates)
                return self._json(job.snapshot())
            self._error("找不到頁面", 404)
        except Exception as e:
            self._error(str(e), 400)

    def _upload(self):
        name = urllib.parse.unquote(self.headers.get("X-Filename", "audio.mp3"))
        ext = os.path.splitext(name)[1].lower()
        if ext not in AUDIO_EXTS:
            return self._error(f"唔支援「{ext or name}」格式，請用 mp3、wav 或 m4a。")
        length = int(self.headers.get("Content-Length") or 0)
        if length <= 0:
            return self._error("檔案係空嘅。")
        if length > MAX_UPLOAD:
            return self._error("檔案太大（上限 2GB）。")
        os.makedirs(UPLOAD_DIR, exist_ok=True)
        upload_id = uuid.uuid4().hex[:12]
        dest = os.path.join(UPLOAD_DIR, upload_id + ext)
        remaining = length
        with open(dest, "wb") as f:
            while remaining > 0:
                chunk = self.rfile.read(min(1 << 20, remaining))
                if not chunk:
                    break
                f.write(chunk)
                remaining -= len(chunk)
        if remaining:
            os.remove(dest)
            return self._error("上載中斷，請再試。")
        self._json({"upload_id": upload_id + ext, "name": name, "bytes": length})

    def _create_job(self):
        body = self._read_json()
        mode = body.get("mode")
        language = body.get("language", "auto")
        tone = body.get("tone", "narration")
        voice = body.get("voice", "WanLung")
        if tone not in tts.TONES or voice not in tts.VOICES or language not in pipeline.LANGS:
            return self._error("選項無效")
        params = {"mode": mode, "language": language, "tone": tone, "voice": voice,
                  "filename": pipeline.safe_filename(body.get("filename", ""))}
        upload_path = None
        if mode == "text":
            text = (body.get("text") or "").strip()
            if not text:
                return self._error("請先貼上文字。")
            if language == "auto":
                return self._error("文字模式請手動揀原文語言：普通話或英文。")
            params["text"] = text
        elif mode == "audio":
            upload_id = os.path.basename(body.get("upload_id") or "")
            upload_path = os.path.join(UPLOAD_DIR, upload_id)
            if not upload_id or not os.path.isfile(upload_path):
                return self._error("請先揀音訊檔。")
            params["original_name"] = body.get("original_name", "")
        else:
            return self._error("請揀輸入方式。")
        job = manager.create(params, upload_path)
        self._json(job.snapshot())


def find_port(preferred: int) -> int:
    for port in [preferred] + list(range(preferred + 1, preferred + 30)):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            if os.name != "nt":  # match HTTPServer's allow_reuse_address so TIME_WAIT doesn't block
                s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            try:
                s.bind(("127.0.0.1", port))
                return port
            except OSError:
                continue
    raise SystemExit("搵唔到可用嘅端口。")


def main():
    global manager
    ap = argparse.ArgumentParser(description="普通話／英文 → 粵語配音（本機網頁介面）")
    ap.add_argument("--port", type=int, default=7860)
    ap.add_argument("--no-browser", action="store_true", help="唔好自動打開瀏覽器")
    args = ap.parse_args()

    if not shutil.which("ffmpeg"):
        print("警告：找不到 ffmpeg，請先安裝並加入 PATH，否則無法處理音訊。", flush=True)
    manager = pipeline.JobManager()
    port = find_port(args.port)
    server = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    url = f"http://127.0.0.1:{port}/"
    print(f"粵語配音介面已啟動：{url}", flush=True)
    print(f"成品同文稿會保存喺：{pipeline.OUTPUT_DIR}", flush=True)
    print("按 Ctrl+C 結束。", flush=True)
    if not args.no_browser:
        threading.Timer(0.8, lambda: webbrowser.open(url)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n已結束。")


if __name__ == "__main__":
    main()
