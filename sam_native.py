"""SAM3 native video tracking with independent state per concept."""

import time
import os
from pathlib import Path
import sys
from unittest.mock import patch

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "vendor/sam3"))

import cv2
import torch
from sam3.model_builder import build_sam3_video_model
from sam_concepts import concepts, prompt
from sam_masks import render


class VideoFrames:
    """Indexed input for SAM3's single-GPU lookahead. Keep originals until export."""

    def __init__(self, capture, count, size, side):
        self.cap, self.count, self.size, self.side = capture, count, size, side
        self.next = 0
        self.images = {}
        self.tensors = {}

    def __len__(self):
        return self.count

    def __getitem__(self, index):
        index = int(index)
        if not 0 <= index < self.count:
            raise IndexError(index)
        while self.next <= index:
            ok, frame = self.cap.read()
            if not ok:
                raise ValueError(f"视频在第 {self.next + 1} 帧提前结束。")
            if frame.shape[1::-1] != self.size:
                frame = cv2.resize(frame, self.size, interpolation=cv2.INTER_AREA)
            self.images[self.next] = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            self.next += 1
        if index not in self.tensors:
            pixels = cv2.resize(
                self.images[index],
                (self.side, self.side),
                interpolation=cv2.INTER_CUBIC,
            )
            self.tensors[index] = (
                torch.from_numpy(pixels)
                .cuda()
                .permute(2, 0, 1)
                .float()
                .div_(127.5)
                .sub_(1)
            )
        return self.tensors[index]


def prune(state, idx, model, last_seen, visible):
    # No reverse or interactive passes. Drop exported masks and historic scores.
    state["cached_frame_outputs"].pop(idx, None)
    metadata = state["tracker_metadata"]
    metadata["obj_id_to_tracker_score_frame_wise"].pop(idx, None)
    last_seen.update({int(oid): idx for oid in visible})
    for oid in metadata["obj_ids_all_gpu"].tolist():
        if idx - last_seen.setdefault(oid, idx) >= 90:
            # Do not evict a reappearance in SAM3's pending hot-start frames.
            if not any(
                oid in masks and masks[oid].any().item()
                for masks in state["cached_frame_outputs"].values()
            ):
                # The newest pending output shares this dictionary. Removing
                # a track must not delete its score from the buffered frame.
                metadata["obj_id_to_score"] = metadata["obj_id_to_score"].copy()
                model.remove_object(state, oid)
                last_seen.pop(oid, None)
    if idx % 8:
        return
    for s in state["tracker_inference_states"]:
        # Preserve the first and recent conditioning frames, recent pointers and
        # all frames that could still pass SAM3's forward memory selection.
        outputs = s["output_dict"]
        cond = sorted(outputs["cond_frame_outputs"])
        history = outputs["non_cond_frame_outputs"]
        current = max([*history, *cond], default=-1)
        selected = model.tracker.frame_filter(
            outputs, False, current + 1, state["num_frames"], 1
        )
        keep = set(selected)
        discard = [i for i in history if i < current - 18 and i not in keep]
        for cache in [outputs, *s["output_dict_per_obj"].values()]:
            for i in discard:
                cache["non_cond_frame_outputs"].pop(i, None)
            for i in cond[1:-5]:
                cache["cond_frame_outputs"].pop(i, None)
        # SAM3 checks the prompt, input and output indices at every reconditioning.
        for i in discard + cond[1:-5]:
            s["frames_already_tracked"].pop(i, None)
            for indices in s["consolidated_frame_inds"].values():
                indices.discard(i)
            for key in ("mask_inputs_per_obj", "point_inputs_per_obj"):
                for inputs in s[key].values():
                    inputs.pop(i, None)


def concept_stream(model, source, frames, label):
    width, height = frames.size
    with patch(
        "sam3.model.sam3_video_inference.load_resource_as_video_frames",
        return_value=(frames, height, width),
    ):
        state = model.init_state(resource_path=str(source))
    last_seen = {}
    model.add_prompt(inference_state=state, frame_idx=0, text_str=prompt(label))
    for idx, out in model.propagate_in_video(state, start_frame_idx=0, reverse=False):
        prune(state, idx, model, last_seen, out["out_obj_ids"])
        yield idx, out


def predict(source, count, size, query):
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
        yield from _predict(source, count, size, query)


def _predict(source, count, size, query):
    cv2.setNumThreads(2)
    torch.set_num_threads(4)
    model = build_sam3_video_model(
        checkpoint_path=os.environ.get("SAM3_CHECKPOINT", str(ROOT / "models/sam3.pt")),
        load_from_HF=False,
        device="cuda",
        compile=False,
    ).eval()
    cap = cv2.VideoCapture(str(source), cv2.CAP_FFMPEG)
    try:
        width, height = size
        frames = VideoFrames(cap, count, size, model.image_size)
        # A second prompt on the same SAM3 state would erase the first.
        # Decode only once and release each frame after all concepts yield it.
        labels = concepts(query)
        streams = [concept_stream(model, source, frames, label) for label in labels]
        start = time.monotonic()
        for idx, batch in enumerate(zip(*streams, strict=True)):
            if any(frame_no != idx for frame_no, _ in batch):
                raise RuntimeError("SAM3 各类别的输出帧未对齐。")
            frames.tensors.pop(idx, None)
            data = render(frames.images.pop(idx), labels, [out for _, out in batch])
            yield dict(
                **data,
                frame=idx,
                width=width,
                height=height,
                seconds=round(time.monotonic() - start, 4),
                peak_allocated_mib=round(torch.cuda.max_memory_allocated() / 2**20),
                peak_reserved_mib=round(torch.cuda.max_memory_reserved() / 2**20),
            )
            start = time.monotonic()
    finally:
        cap.release()
