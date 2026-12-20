"""Local browser video uploads and live frame sessions."""

import base64
import json
import math
import multiprocessing
import os
from pathlib import Path
import re
import secrets
import shutil
import subprocess
import tempfile
import threading
import time
import traceback
from zipfile import ZipFile
from flask import Response, request, jsonify, send_file, abort

ROOT = Path(__file__).resolve().parent
from sam_concepts import concepts, prompt

OUTPUT = ROOT / "outputs" / "tracking"
FILES = ("tracked.mp4", "tracks.json", "masks.zip")


def options():
    query = request.form.get("query", "car, speed bump").strip()
    if len(query) > 300 or re.search(r"[<>]", query):
        raise ValueError("目标最多 300 个字符，不能包含尖括号。")
    return dict(
        engine="sam3",
        query=", ".join(concepts(query)),
        task="concept",
        token=secrets.token_hex(16),
    )


def encoded(jpg):
    return "data:image/jpeg;base64," + base64.b64encode(jpg).decode()


def line(**kwargs):
    return json.dumps(kwargs, ensure_ascii=False) + "\n"


def native_worker(pipe, source, count, size, query):
    try:
        from sam_native import predict

        for result in predict(source, count, size, query):
            pipe.send(result)
        pipe.send(None)
    except (BrokenPipeError, EOFError):
        pass
    except Exception as exc:
        traceback.print_exc()
        pipe.send(dict(error=str(exc)[:300] or type(exc).__name__))
    finally:
        pipe.close()


def native_frames(source, count, size, query):
    ctx = multiprocessing.get_context("spawn")
    receiver, sender = ctx.Pipe(duplex=False)
    child = ctx.Process(
        target=native_worker, args=(sender, source, count, size, query), daemon=True
    )
    child.start()
    sender.close()
    try:
        while True:
            if not receiver.poll(360):
                raise TimeoutError("SAM3 推理超时，请检查显卡。")
            data = receiver.recv()
            if data is None:
                break
            if "error" in data:
                raise RuntimeError(data["error"])
            yield data
    except EOFError:
        raise RuntimeError("SAM3 进程意外退出，请查看服务日志。")
    finally:
        receiver.close()
        child.join(2)
        if child.is_alive():
            child.terminate()
            child.join(3)
        if child.is_alive():
            child.kill()
            child.join()
        child.close()


class TrackingAPI:
    def __init__(self, app):
        self.lock = threading.Lock()
        app.add_url_rule("/", "home", lambda: send_file(ROOT / "tracking.html"))
        app.add_url_rule(
            "/tracking", "tracking", lambda: send_file(ROOT / "tracking.html")
        )
        app.add_url_rule("/demo/<name>", view_func=self.demo)
        app.add_url_rule("/track/video", view_func=self.video, methods=["POST"])
        app.add_url_rule("/track/output/<token>/<name>", view_func=self.output)

    def demo(self, name):
        if name not in ("tracked.mp4", "highlights.mp4", "preview.jpg"):
            abort(404)
        return send_file(ROOT / "demo" / name, conditional=True)

    def output(self, token, name):
        path = OUTPUT / token / name
        if (
            not re.fullmatch("[0-9a-f]{32}", token)
            or name not in FILES
            or not path.is_file()
        ):
            abort(404)
        return send_file(
            path, as_attachment=request.args.get("download") == "1", conditional=True
        )

    def video(self):
        try:
            cfg = options()
        except ValueError as exc:
            return jsonify(error=str(exc)), 400
        if "video" not in request.files:
            return jsonify(error="请选择视频。"), 400
        if not self.lock.acquire(blocking=False):
            return jsonify(error="另一个任务正在使用显卡。"), 409
        try:
            OUTPUT.mkdir(exist_ok=True, parents=True)
            temp = tempfile.TemporaryDirectory(dir=OUTPUT)
            folder = Path(temp.name)
            source = folder / "input.video"
            request.files["video"].save(source)
            closed = False

            def close():
                nonlocal closed
                if closed:
                    return
                closed = True
                try:
                    temp.cleanup()
                finally:
                    self.lock.release()

            def stream():
                # Complete cleanup before reporting completion so the next
                # video request can claim the GPU immediately.
                try:
                    final = yield from self.process_video(cfg, source, folder)
                finally:
                    close()
                yield final

            response = Response(stream(), mimetype="application/x-ndjson")
            response.call_on_close(close)
            return response
        except BaseException:
            self.lock.release()
            raise

    def process_video(self, cfg, source, folder):
        # Only open local video containers, never playlist, URL or image-sequence inputs.
        os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"] = (
            "protocol_whitelist;file|format_whitelist;mov,mp4,m4a,3gp,3g2,mj2,matroska,webm,avi"
        )
        import cv2

        cap = cv2.VideoCapture(str(source), cv2.CAP_FFMPEG)
        encoder = frames = None
        try:
            if not cap.isOpened():
                raise ValueError("无法读取视频，请尝试 MP4、MOV、WebM 或 AVI。")
            fps = cap.get(cv2.CAP_PROP_FPS)
            if not math.isfinite(fps) or not 0.1 <= fps <= 240:
                fps = 30
            total = max(0, int(cap.get(cv2.CAP_PROP_FRAME_COUNT)))
            w, h = [
                int(cap.get(k))
                for k in (cv2.CAP_PROP_FRAME_WIDTH, cv2.CAP_PROP_FRAME_HEIGHT)
            ]
            if min(w, h) < 2 or w * h > 25000000:
                raise ValueError("无效的分辨率或视频超过 2500 万像素。")
            start = time.monotonic()
            # Count decodable frames: WebM and variable-rate inputs often
            # have incorrect metadata. The native model needs the exact length.
            total = 0
            while cap.grab():
                total += 1
            cap.release()
            if not total:
                raise ValueError("没有可解码的视频帧。")
            scale = min(1, 1920 / w, 1080 / h)
            size = (max(1, round(w * scale)), max(1, round(h * scale)))
            frames = native_frames(source, total, size, cfg["query"])
            yield line(stage="start", total=total, fps=fps, engine=cfg["engine"])
            rows = []
            with ZipFile(folder / "masks.zip", "w") as masks:
                for data in frames:
                    if data["frame"] != len(rows):
                        raise RuntimeError("输出帧序号不连续。")
                    if (
                        len(rows) % 100 == 0
                        and shutil.disk_usage(folder).free < 1024**3
                    ):
                        raise ValueError("磁盘空间不足，请清理后重试。")
                    if encoder is None:
                        size = data["width"], data["height"]
                        encoder = subprocess.Popen(
                            [
                                "ffmpeg",
                                "-loglevel",
                                "error",
                                "-f",
                                "image2pipe",
                                "-vcodec",
                                "mjpeg",
                                "-framerate",
                                str(fps),
                                "-i",
                                "pipe:0",
                                "-vf",
                                "pad=ceil(iw/2)*2:ceil(ih/2)*2",
                                "-c:v",
                                "libx264",
                                "-preset",
                                "veryfast",
                                "-threads",
                                "3",
                                "-pix_fmt",
                                "yuv420p",
                                "-crf",
                                "18",
                                "-movflags",
                                "+faststart",
                                str(folder / "tracked.mp4"),
                            ],
                            stdin=subprocess.PIPE,
                        )
                    jpg = data.pop("preview")
                    encoder.stdin.write(jpg)
                    masks.writestr(f"{len(rows):06d}.png", data.pop("mask"))
                    data["time_s"] = round(len(rows) / fps, 4)
                    rows.append(data)
                    yield line(stage="frame", total=total, preview=encoded(jpg), **data)
            if not rows:
                raise ValueError("没有可解码的视频帧。")
            if len(rows) != total:
                raise RuntimeError("SAM3 输出帧数与输入不符。")
            encoder.stdin.close()
            if encoder.wait(timeout=60):
                raise RuntimeError("视频编码失败，请检查 FFmpeg。")
            meta = dict(
                engine=cfg["engine"],
                query=cfg["query"],
                task=cfg["task"],
                fps=fps,
                source_size=[w, h],
                size=size,
                count=len(rows),
                elapsed=round(time.monotonic() - start, 2),
            )
            meta.update(
                prompts={label: prompt(label) for label in concepts(cfg["query"])},
                peak_allocated_mib=rows[-1]["peak_allocated_mib"],
                peak_reserved_mib=rows[-1]["peak_reserved_mib"],
                mask_bits=16,
            )
            (folder / "tracks.json").write_text(
                json.dumps(dict(**meta, frames=rows), ensure_ascii=False)
            )
            dest = OUTPUT / cfg["token"]
            dest.mkdir()
            for name in FILES:
                (folder / name).replace(dest / name)
            return line(stage="done", token=cfg["token"], **meta)
        except Exception as exc:
            traceback.print_exc()
            return line(stage="error", error=str(exc)[:350])
        finally:
            cap.release()
            if frames is not None:
                frames.close()
            if encoder and encoder.poll() is None:
                encoder.terminate()
                try:
                    encoder.wait(timeout=3)
                except subprocess.TimeoutExpired:
                    encoder.kill()
                    encoder.wait()
