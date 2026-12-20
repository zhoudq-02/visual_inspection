import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sam_masks import render
from sam_concepts import concepts, prompt, BUMP
import cv2, numpy as np

rgb = np.zeros((480, 640, 3), np.uint8)


def mask(x, y, w, h):
    a = np.zeros(rgb.shape[:2], bool)
    a[y : y + h, x : x + w] = True
    return a


def output(*masks):
    return {"out_obj_ids": list(range(len(masks))), "out_binary_masks": masks}


car = output(mask(120, 50, 90, 130))
bump = output(mask(0, 160, 500, 25), mask(530, 25, 22, 175), mask(280, 270, 30, 9))
labels = concepts("车辆，减速带")
assert labels == ["car", BUMP] and concepts("car, 汽车") == ["car"]
for l, outs in [
    (labels, [car, bump]),
    (labels[::-1], [bump, car]),
    ([BUMP], [bump]),
    (["car"], [car]),
]:
    data = render(rgb, l, outs)
    m = cv2.imdecode(np.frombuffer(data["mask"], np.uint8), -1)
    assert m.dtype == np.uint16 and len(data["results"]) == len(l)
    assert set(np.unique(m)) == set(range(len(l) + 1))
    if "car" in l:
        assert m[170, 150] == 1 + l.index("car")
    if BUMP in l:
        assert m[170, 12] == 1 + l.index(BUMP)
    assert not m[260:, :].any() and not m[:, 525:].any()
    for o in data["results"]:
        assert (m == o["id"]).sum() == o["pixels"]
assert not render(rgb, labels, [output(), output()])["results"]
print("OK: aliases, single and two prompts, mask ownership and geometry, no targets")
