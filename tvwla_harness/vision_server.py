#!/usr/bin/env python3
"""TVWLA-Harness vision server: frozen open-vocabulary detection + promptable segmentation over loopback HTTP.

Runs completely offline using locally pre-staged Hugging Face weights (``HF_HUB_OFFLINE=1``):

  CUDA_VISIBLE_DEVICES=5 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \\
      python vision_server.py --host 127.0.0.1 --port 18983

Endpoints:
  GET  /health
  POST /detect   {image_png_b64, queries: [str], threshold}
                 -> {ok, detections: [{query, score, box_xyxy, detector}]}
  POST /segment  {image_png_b64, prompts: [{box_xyxy?: [4], points?: [[x, y]], labels?: [1|0]}]}
                 -> {ok, masks: [{mask_png_b64, score, area}]}
"""

from __future__ import annotations

import argparse
import base64
import io
import json
import os
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Dict, List

import numpy as np
import torch
from PIL import Image
from transformers import (
    AutoModelForZeroShotObjectDetection,
    AutoProcessor,
    Owlv2ForObjectDetection,
    Owlv2Processor,
    Sam2Model,
    Sam2Processor,
)


def _clip_box(box, w: int, h: int):
    x0 = float(np.clip(box[0], 0.0, w))
    y0 = float(np.clip(box[1], 0.0, h))
    x1 = float(np.clip(box[2], 0.0, w))
    y1 = float(np.clip(box[3], 0.0, h))
    return x0, y0, x1, y1


def _mask_bbox(m: np.ndarray):
    ys, xs = np.nonzero(m)
    if len(xs) == 0:
        return [0.0, 0.0, 0.0, 0.0]
    return [float(xs.min()), float(ys.min()), float(xs.max()), float(ys.max())]


def _box_iou(a, b) -> float:
    x0, y0, x1, y1 = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, x1 - x0) * max(0.0, y1 - y0)
    u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / u if u > 0 else 0.0


class VisionEngine:
    """Frozen GroundingDINO + OWLv2 + SAM 2.1 inference engine (strictly local offline weights)."""

    def __init__(self, device: str = "cuda") -> None:
        torch.autograd.set_grad_enabled(False)
        self.device = device if (device.startswith("cuda") and torch.cuda.is_available()) else "cpu"
        offline = os.environ.get("HF_HUB_OFFLINE", "1") == "1"
        kw = {"local_files_only": offline}
        self.gd_proc = AutoProcessor.from_pretrained("IDEA-Research/grounding-dino-base", **kw)
        self.gd = AutoModelForZeroShotObjectDetection.from_pretrained("IDEA-Research/grounding-dino-base", **kw).to(self.device).eval()
        self.owl_proc = Owlv2Processor.from_pretrained("google/owlv2-base-patch16-ensemble", **kw)
        self.owl = Owlv2ForObjectDetection.from_pretrained("google/owlv2-base-patch16-ensemble", **kw).to(self.device).eval()
        self.sam_proc = Sam2Processor.from_pretrained("facebook/sam2.1-hiera-small", **kw)
        self.sam = Sam2Model.from_pretrained("facebook/sam2.1-hiera-small", **kw).to(self.device).eval()

    def detect(self, img: Image.Image, queries: List[str], threshold: float) -> List[Dict[str, Any]]:
        w, h = img.size
        out: List[Dict[str, Any]] = []
        gd_thr = max(0.14, float(threshold))
        qs = [str(q).strip() for q in queries if str(q).strip()]
        if qs:
            # Batch GroundingDINO prompt for fast single-pass multi-query inference
            text = ". ".join(q.rstrip(".") for q in qs[:12]) + "."
            inp = self.gd_proc(images=img, text=text, return_tensors="pt").to(self.device)
            res = self.gd_proc.post_process_grounded_object_detection(
                self.gd(**inp), inp.input_ids, threshold=gd_thr, text_threshold=0.18, target_sizes=[(h, w)]
            )[0]
            labels = res.get("text_labels", res.get("labels", []))
            for lab, score, box in zip(labels, res["scores"].tolist(), res["boxes"].tolist()):
                x0, y0, x1, y1 = _clip_box(box, w, h)
                if x1 - x0 >= 4 and y1 - y0 >= 4:
                    out.append(
                        {
                            "query": str(lab).strip() or "object",
                            "score": round(float(score), 4),
                            "box_xyxy": [round(x0, 1), round(y0, 1), round(x1, 1), round(y1, 1)],
                            "detector": "gdino",
                        }
                    )
            inp_owl = self.owl_proc(text=[qs[:16]], images=img, return_tensors="pt").to(self.device)
            s = max(w, h)
            res_owl = self.owl_proc.post_process_grounded_object_detection(
                self.owl(**inp_owl), threshold=max(0.09, float(threshold) * 0.65), target_sizes=[(s, s)], text_labels=[qs[:16]]
            )[0]
            labels_owl = res_owl.get("text_labels", res_owl.get("labels", []))
            for lab, score, box in zip(labels_owl, res_owl["scores"].tolist(), res_owl["boxes"].tolist()):
                x0, y0, x1, y1 = _clip_box(box, w, h)
                if x1 - x0 >= 4 and y1 - y0 >= 4:
                    out.append(
                        {
                            "query": str(lab).strip() or "object",
                            "score": round(float(score), 4),
                            "box_xyxy": [round(x0, 1), round(y0, 1), round(x1, 1), round(y1, 1)],
                            "detector": "owlv2",
                        }
                    )
        out.sort(key=lambda d: -float(d["score"]))
        return out

    def segment(self, img: Image.Image, prompts: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        results: List[Dict[str, Any]] = []
        for p in prompts:
            kwargs: Dict[str, Any] = {"images": img, "return_tensors": "pt"}
            if p.get("box_xyxy") is not None:
                kwargs["input_boxes"] = [[[float(v) for v in p["box_xyxy"]]]]
            if p.get("points"):
                pts = [[float(x), float(y)] for x, y in p["points"]]
                labs = [int(v) for v in (p.get("labels") or [1] * len(pts))]
                kwargs["input_points"] = [[pts]]
                kwargs["input_labels"] = [[labs]]
            inp = self.sam_proc(**kwargs).to(self.device)
            outputs = self.sam(**inp, multimask_output=True)
            masks = self.sam_proc.post_process_masks(outputs.pred_masks.cpu(), inp["original_sizes"])[0]
            scores = outputs.iou_scores.cpu().numpy().reshape(-1)
            m = masks.reshape(-1, masks.shape[-2], masks.shape[-1]).numpy() > 0
            n = min(m.shape[0], len(scores))
            if p.get("box_xyxy") is not None:
                box = [float(v) for v in p["box_xyxy"]]
                fit = [_box_iou(_mask_bbox(m[i]), box) + 0.25 * float(scores[i]) for i in range(n)]
                k = int(np.argmax(fit))
            else:
                k = int(np.argmax(scores[:n]))
            mask = m[k].astype(np.uint8) * 255
            buf = io.BytesIO()
            Image.fromarray(mask).save(buf, format="PNG")
            results.append(
                {
                    "mask_png_b64": base64.b64encode(buf.getvalue()).decode("ascii"),
                    "score": round(float(scores[k]), 4),
                    "area": int((mask > 0).sum()),
                }
            )
        return results


def main() -> None:
    ap = argparse.ArgumentParser(description="TVWLA-Harness offline vision server")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=18983)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()
    t0 = time.time()
    vision = VisionEngine(device=args.device)
    dummy = Image.fromarray(np.zeros((480, 640, 3), dtype=np.uint8))
    vision.detect(dummy, ["cube"], 0.3)
    vision.segment(dummy, [{"box_xyxy": [100, 100, 200, 200]}])
    print(f"[TVWLA-Harness vision] ready on {args.host}:{args.port} ({vision.device}) in {time.time() - t0:.1f}s", flush=True)
    lock = threading.Lock()

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt, *a):
            return

        def _reply(self, code: int, obj: Dict[str, Any]):
            body = json.dumps(obj).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            if self.path == "/health":
                self._reply(200, {"ok": True, "service": "TVWLA-Harness-vision"})
            else:
                self.send_error(404)

        def do_POST(self):
            try:
                req = json.loads(self.rfile.read(int(self.headers.get("Content-Length", "0"))).decode("utf-8"))
                img = Image.open(io.BytesIO(base64.b64decode(req["image_png_b64"]))).convert("RGB")
                with lock, torch.inference_mode():
                    if self.path == "/detect":
                        res = {
                            "ok": True,
                            "detections": vision.detect(img, list(req.get("queries") or []), float(req.get("threshold", 0.2))),
                        }
                    elif self.path == "/segment":
                        res = {"ok": True, "masks": vision.segment(img, list(req.get("prompts") or []))}
                    else:
                        self.send_error(404)
                        return
                self._reply(200, res)
            except Exception as exc:  # noqa: BLE001
                self._reply(500, {"ok": False, "error": f"{type(exc).__name__}: {exc}"})

    ThreadingHTTPServer((args.host, args.port), Handler).serve_forever()


if __name__ == "__main__":
    main()
