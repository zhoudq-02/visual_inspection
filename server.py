"""Local-only SAM3 video upload service."""

from pathlib import Path
import os
import shutil
from flask import Flask, request, jsonify, abort
from werkzeug.serving import make_server
from tracking_api import TrackingAPI, ROOT

app = Flask(__name__, static_folder=None)
app.config.update(
    MAX_CONTENT_LENGTH=512 * 1024**2, TRUSTED_HOSTS=["127.0.0.1", "localhost"]
)
tracking = TrackingAPI(app)


def checkpoint():
    return Path(os.environ.get("SAM3_CHECKPOINT", ROOT / "models/sam3.pt"))


@app.before_request
def validate_request():
    if request.method == "POST":
        if request.headers.get(
            "Origin", request.host_url.rstrip("/")
        ) != request.host_url.rstrip("/"):
            abort(403)
        if not checkpoint().is_file():
            return jsonify(error="请先按 README 配置 SAM3 权重。"), 503
        if not shutil.which("ffmpeg"):
            return jsonify(error="请安装支持 libx264 的 FFmpeg。"), 503


@app.after_request
def headers(response):
    response.headers["X-Frame-Options"] = "DENY"
    response.headers["X-Content-Type-Options"] = "nosniff"
    return response


@app.errorhandler(413)
def too_large(_):
    return jsonify(error="视频上传请求上限为 512 MB。"), 413


@app.get("/health")
def health():
    return jsonify(
        engine="sam3",
        checkpoint=checkpoint().is_file(),
        ffmpeg=bool(shutil.which("ffmpeg")),
        busy=tracking.lock.locked(),
    )


if __name__ == "__main__":
    port = int(os.environ.get("PORT", "7860"))
    with make_server("127.0.0.1", port, app, threaded=True) as http:
        print(f"纯 SAM3  http://127.0.0.1:{port}", flush=True)
        http.serve_forever()
