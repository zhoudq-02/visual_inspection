"""Real GPU integration test. Run as a script after placing the SAM3 weights."""

import json
import sys
import zipfile
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from server import app


def test_video(path):
    client = app.test_client()
    assert client.get("/").status_code == 200
    assert client.get("/health").json["checkpoint"]
    assert (
        client.get("/demo/highlights.mp4", headers={"Range": "bytes=0-15"}).status_code
        == 206
    )
    assert client.post("/track/video", data={"query": "a,b,c"}).status_code == 400
    frames = []
    with (
        path.open("rb") as source,
        client.post(
            "/track/video",
            data={"video": (source, path.name), "query": "车辆，减速带"},
            buffered=False,
        ) as response,
    ):
        assert response.status_code == 200
        for raw in response.response:
            row = json.loads(raw)
            assert row["stage"] != "error", row
            if row["stage"] == "frame":
                assert row["frame"] == len(frames)
                frames.append(row["results"])
            else:
                print(row, flush=True)
    assert row["stage"] == "done" and len(frames) == row["count"] > 0
    assert not client.get("/health").json["busy"]
    assert any(obj["label"] == "speed bump" for r in frames for obj in r)
    from tracking_api import OUTPUT

    folder = OUTPUT / row["token"]
    with zipfile.ZipFile(folder / "masks.zip") as archive:
        for i, objects in enumerate(frames):
            m = cv2.imdecode(np.frombuffer(archive.read(f"{i:06d}.png"), np.uint8), -1)
            assert m.dtype == np.uint16 and set(np.unique(m)) - {0} == {
                o["id"] for o in objects
            }
            for obj in objects:
                assert (m == obj["id"]).sum() == obj["pixels"]
    print("Sample labels", sorted({o["label"] for r in frames for o in r}))


if __name__ == "__main__":
    test_video(Path(sys.argv[1]))
