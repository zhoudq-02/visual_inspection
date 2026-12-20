import colorsys
from sam_concepts import BUMP
import cv2
import numpy as np

COLORS = [(65, 235, 162), (255, 195, 50), (83, 187, 255), (255, 99, 150)]


def draw(rgb, indexed, objects, parking=False):
    canvas = rgb.copy()
    for obj in objects:
        if not obj["box"]:
            continue
        oid = obj["id"]
        color = (
            COLORS[oid - 1]
            if oid <= len(COLORS)
            else tuple(
                round(v * 255)
                for v in colorsys.hsv_to_rgb((oid * 0.618034) % 1, 0.63, 1)
            )
        )
        if parking:
            # Keep orange exclusive to road markings in the parking preset.
            palette = [(64, 231, 178), (94, 178, 255), (206, 150, 255), (117, 227, 255)]
            color = (255, 164, 35) if obj["label"] == BUMP else palette[obj["native_id"] % len(palette)]
        mask = (indexed == oid).astype(np.uint8)
        x, y, r, b = obj["box"]
        active = mask.astype(bool)
        canvas[active] = canvas[active] * 0.6 + np.array(color) * 0.4
        outlines, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(canvas, outlines, -1, color, 1)
        cv2.rectangle(canvas, (x, y), (r - 1, b - 1), color, 2)
        cv2.drawMarker(canvas, tuple(obj["center"]), color, cv2.MARKER_CROSS, 14, 2)
        label = (
            str(oid) + " " + obj["label"][:28]
            if obj["label"].isascii()
            else f"ID {oid}"
        )
        if parking and obj["label"] == "car" and r-x < 76:
            label = str(oid)
        tw = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.56, 1)[0][0]
        tx, ty = max(0, min(x, canvas.shape[1] - tw - 12)), max(y, 24)
        cv2.rectangle(canvas, (tx, ty - 24), (tx + tw + 12, ty), color, -1)
        cv2.putText(
            canvas,
            label,
            (tx + 5, ty - 6),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.56,
            (13, 27, 28),
            1,
            cv2.LINE_AA,
        )
    return canvas
