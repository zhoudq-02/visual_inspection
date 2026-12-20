"""Combine SAM3 outputs with independent native IDs into one indexed image."""

import cv2
import numpy as np

from sam_concepts import BUMP
from track_overlay import draw


def road_strip(mask):
    # A garage speed bump spans a lane. Reject narrow wheel stops and upright
    # striped column protectors, even when they have strong text matches.
    _, _, w, h = cv2.boundingRect(mask.astype(np.uint8))
    return w >= 0.15 * mask.shape[1] and w >= 1.7 * h


def render(rgb, labels, outputs):
    indexed = np.zeros(rgb.shape[:2], dtype=np.uint16)
    candidates = []
    for category, (label, out) in enumerate(zip(labels, outputs, strict=True)):
        for raw, mask in zip(out["out_obj_ids"], out["out_binary_masks"], strict=True):
            if label == BUMP and not road_strip(mask):
                continue
            oid = int(raw) * len(labels) + category + 1
            if not 1 <= oid <= 65535:
                raise ValueError("目标编号超出 16 位掩码范围，请缩短视频。")
            candidates.append((oid, int(raw), label, mask))
    # A visible vehicle occludes the road. For other classes give priority
    # to the first prompt. Compute boxes only from the final exported pixels.
    for oid, _, label, mask in sorted(candidates, key=lambda x: x[2] == BUMP):
        indexed[mask & (indexed == 0)] = oid
    objects = []
    for oid, raw, label, _ in candidates:
        mask = (indexed == oid).astype(np.uint8)
        area = cv2.countNonZero(mask)
        if not area:
            continue
        x, y, w, h = cv2.boundingRect(mask)
        objects.append(
            dict(
                id=oid,
                native_id=raw,
                label=label,
                box=[x, y, x + w, y + h],
                center=[x + w // 2, y + h // 2],
                pixels=area,
            )
        )
    canvas = draw(rgb, indexed, objects, parking=BUMP in labels)
    jpg = cv2.imencode(
        ".jpg", cv2.cvtColor(canvas, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 88]
    )[1]
    return dict(
        preview=jpg.tobytes(),
        mask=cv2.imencode(".png", indexed)[1].tobytes(),
        results=objects,
    )
