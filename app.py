"""Subtitle Studio — one-word SRT subtitle generator with live streaming."""

import io
import json
import os
import socket
import threading
import time
import uuid
from pathlib import Path

import whisper
from flask import Flask, Response, jsonify, render_template, request, send_file

# ── Config ──
UPLOAD_DIR = Path(__file__).parent / "uploads"
OUTPUT_DIR = Path(__file__).parent / "outputs"
MAX_MB = 2000
ALLOWED_EXT = frozenset({
    ".mp4", ".mov", ".avi", ".mkv", ".webm", ".m4v",
    ".mp3", ".wav", ".m4a", ".flac", ".ogg", ".aac", ".wma",
})

UPLOAD_DIR.mkdir(exist_ok=True)
OUTPUT_DIR.mkdir(exist_ok=True)

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = MAX_MB * 1024 * 1024
app.jinja_env.auto_reload = True
app.config["TEMPLATES_AUTO_RELOAD"] = True

jobs: dict[str, dict] = {}

# ── Network ──
def get_lan_ip() -> str:
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.connect(("8.8.8.8", 80))
        return s.getsockname()[0]
    except Exception:
        return "127.0.0.1"

LAN_IP = get_lan_ip()
PORT = int(os.environ.get("PORT", 5001))
TUNNEL_URL = os.environ.get("TUNNEL_URL", "")
BASE_URL = TUNNEL_URL if TUNNEL_URL else f"http://{LAN_IP}:{PORT}"

# ── QR code ──
try:
    import qrcode
    _qr_avail = True
except ImportError:
    _qr_avail = False

# ── Helpers ──
def allowed_file(name: str) -> bool:
    return Path(name).suffix.lower() in ALLOWED_EXT


def fmt_ts(seconds: float) -> str:
    total = int(seconds)
    millis = int(seconds * 1000) % 1000
    h, m = divmod(total, 3600)
    m, s = divmod(m, 60)
    return f"{h:02d}:{m:02d}:{s:02d},{millis:03d}"


# ── Background worker ──
def transcribe(job_id: str, video_path: Path, model_name: str) -> None:
    job = jobs.get(job_id, {})
    out_path = OUTPUT_DIR / f"{job_id}.srt"

    def emit(data: dict) -> None:
        job.setdefault("events", []).append(data)

    try:
        emit({"type": "stage", "label": "Loading model…", "pct": 5})
        model = whisper.load_model(model_name)

        emit({"type": "stage", "label": "Transcribing audio…", "pct": 15})
        result = model.transcribe(str(video_path), word_timestamps=True, verbose=False)

        segments = result.get("segments", [])
        total = len(segments)
        lines: list[str] = []
        words: list[dict] = []
        count = 0

        for idx, seg in enumerate(segments):
            for wd in seg.get("words", []):
                w = wd["word"].strip().rstrip(",")
                if not w:
                    continue
                count += 1
                s, e = wd["start"], wd["end"]
                lines.append(f"{count}\n{fmt_ts(s)} --> {fmt_ts(e)}\n{w}\n\n")
                words.append({"i": count, "w": w, "s": round(s, 2), "e": round(e, 2)})
                if count >= 5000:
                    break
            pct = 15 + int((idx + 1) / max(total, 1) * 70)
            job["pct"] = pct
            job["count"] = count
            emit({"type": "progress", "pct": pct, "count": count, "word": words[-1] if words else None})
            if count >= 5000:
                break

        emit({"type": "stage", "label": "Writing subtitle file…", "pct": 90})
        out_path.write_text("".join(lines), encoding="utf-8")
        elapsed = round(time.time() - job.get("_t0", time.time()), 1)

        job["done"] = True
        job["ok"] = True
        job["count"] = count
        job["out"] = str(out_path)
        emit({
            "type": "done", "count": count, "elapsed": elapsed,
            "url": f"/api/download/{job_id}",
            "preview": "".join(lines[:90]),
            "words": words[:300],
        })

    except Exception as exc:
        job["done"] = True
        job["ok"] = False
        emit({"type": "error", "msg": str(exc)})

    finally:
        video_path.unlink(missing_ok=True)
        emit({"type": "_flush"})


# ── Routes ──
@app.route("/")
def index():
    return render_template("index.html", ip=LAN_IP, port=PORT, base=BASE_URL)


# ── QR code endpoint ──
@app.route("/api/qr")
def qr_api():
    """Return a QR code PNG for the base URL."""
    import qrcode
    from qrcode.image.pil import PilImage
    img: PilImage = qrcode.make(BASE_URL, box_size=10, border=2)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    buf.seek(0)
    return Response(buf.getvalue(), mimetype="image/png")


@app.route("/api/network")
def network_api():
    return jsonify({"ip": LAN_IP, "port": PORT, "url": BASE_URL})


@app.route("/api/upload", methods=["POST"])
def upload():
    if "video" not in request.files:
        return jsonify({"error": "No file"}), 400

    f = request.files["video"]
    if not f.filename or not allowed_file(f.filename):
        return jsonify({"error": "Unsupported format"}), 400

    model = request.form.get("model", "turbo")
    if model not in ("tiny", "base", "small", "medium", "large", "turbo"):
        model = "turbo"

    ext = Path(f.filename).suffix
    jid = uuid.uuid4().hex[:12]
    path = UPLOAD_DIR / f"{jid}{ext}"
    f.save(path)

    jobs[jid] = {"pct": 0, "count": 0, "done": False, "ok": False, "events": [], "_t0": time.time()}
    threading.Thread(target=transcribe, args=(jid, path, model), daemon=True).start()
    return jsonify({"job": jid})


@app.route("/api/stream/<job_id>")
def stream(job_id: str):
    job = jobs.get(job_id)
    if not job:
        return jsonify({"error": "Not found"}), 404

    def gen():
        idx = 0
        while True:
            evts = job.get("events", [])
            while idx < len(evts):
                data = evts[idx]
                idx += 1
                yield f"data: {json.dumps(data)}\n\n"
                if data.get("type") == "_flush":
                    return
            if job.get("done"):
                break
            time.sleep(0.25)

    return Response(gen(), mimetype="text/event-stream")


@app.route("/api/download/<job_id>")
def download(job_id: str):
    job = jobs.get(job_id)
    if not job or not job.get("out"):
        return jsonify({"error": "Not found"}), 404
    path = Path(job["out"])
    if not path.exists():
        return jsonify({"error": "File gone"}), 404
    return send_file(str(path), as_attachment=True, download_name=f"subtitles_{job_id[:8]}.srt")


@app.route("/api/cleanup", methods=["POST"])
def cleanup():
    jid = (request.json or {}).get("job")
    if jid and jid in jobs:
        p = jobs[jid].get("out", "")
        if p:
            Path(p).unlink(missing_ok=True)
        del jobs[jid]
        return jsonify({"ok": True})
    return jsonify({"ok": False}), 404


# ── Cleanup old files ──
def _cleaner():
    while True:
        time.sleep(3600)
        now = time.time()
        for d in (OUTPUT_DIR, UPLOAD_DIR):
            for p in d.iterdir():
                if p.is_file() and now - p.stat().st_mtime > 7200:
                    p.unlink(missing_ok=True)


threading.Thread(target=_cleaner, daemon=True).start()


if __name__ == "__main__":
    print(f"*** Subtitle Studio @ {BASE_URL} ***")
    app.run(host="0.0.0.0", port=PORT, threaded=True)
