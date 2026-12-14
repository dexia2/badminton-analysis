#!/usr/bin/env python3
"""Cut the player out of the LHM++ reference crops: background -> white, racket removed.

Two stages, because the two models live in different Python environments on the VM:

1. ``--stage person`` (Colab system Python, ``pip install ultralytics``): YOLOv8x-seg instance
   masks.  COCO separates ``person`` from ``tennis racket``, so the person instance closest to
   the crop centre is a racket-free silhouette (coarse edges).  Writes ``<stem>_person.png``.
2. ``--stage matte`` (LHM++ venv): BiRefNet (``BiRefNet-general-epoch_244.pth`` from
   LHMPP-Prior) gives a fine matte that *includes* the racket; multiplying it by the dilated
   person mask keeps the fine edges and drops the racket.  Writes ``<out>/<stem>.png`` on white
   plus ``mask_sheet.jpg`` (input | matte | result) for a visual check.

    python3 mask_inputs.py --stage person --in-dir /content/avatar/lin_dan/candidates --work /content/avatar/lin_dan/masks
    /content/lvenv/bin/python mask_inputs.py --stage matte --in-dir ... --work ... --out-dir /content/avatar/lin_dan/candidates_masked
"""

from __future__ import annotations

import argparse
import glob
import os
import sys

import cv2
import numpy as np


def stage_person(in_dir: str, work: str) -> None:
    from ultralytics import YOLO

    os.makedirs(work, exist_ok=True)
    model = YOLO("yolov8x-seg.pt")
    for p in sorted(glob.glob(os.path.join(in_dir, "*.png"))):
        img = cv2.imread(p)
        h, w = img.shape[:2]
        r = model.predict(img, classes=[0], conf=0.25, retina_masks=True, verbose=False)[0]
        out = np.zeros((h, w), np.uint8)
        if r.masks is not None and len(r.masks):
            ms = r.masks.data.cpu().numpy() > 0.5
            cx, cy = w / 2, h / 2
            best, best_d = None, 1e9
            for m in ms:
                ys, xs = np.nonzero(m)
                if len(xs) < 500:
                    continue
                d = abs(xs.mean() - cx) / w + abs(ys.mean() - cy) / h - len(xs) / (h * w)
                if d < best_d:
                    best, best_d = m, d
            if best is not None:
                out = best.astype(np.uint8) * 255
        stem = os.path.splitext(os.path.basename(p))[0]
        cv2.imwrite(os.path.join(work, f"{stem}_person.png"), out)
        print(stem, "person px", int((out > 0).sum()))


def stage_matte(in_dir: str, work: str, out_dir: str, lhmpp: str, dilate_px: int) -> None:
    import torch
    from torchvision import transforms

    sys.path.insert(0, lhmpp)  # birefnet.py imports engine.BiRefNet.config
    sys.path.insert(1, os.path.join(lhmpp, "engine/BiRefNet"))
    os.chdir(lhmpp)
    from engine.BiRefNet.models.birefnet import BiRefNet  # noqa: E402
    from engine.BiRefNet.utils import check_state_dict  # noqa: E402

    os.makedirs(out_dir, exist_ok=True)
    net = BiRefNet(bb_pretrained=False)
    sd = torch.load(os.path.join(lhmpp, "pretrained_models/BiRefNet-general-epoch_244.pth"), map_location="cpu")
    net.load_state_dict(check_state_dict(sd))
    net.to("cuda").eval()
    tf = transforms.Compose([
        transforms.ToPILImage(), transforms.Resize((1024, 1024)), transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])
    rows = []
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * dilate_px + 1, 2 * dilate_px + 1))
    for p in sorted(glob.glob(os.path.join(in_dir, "*.png"))):
        stem = os.path.splitext(os.path.basename(p))[0]
        bgr = cv2.imread(p)
        h, w = bgr.shape[:2]
        with torch.no_grad():
            pred = net(tf(bgr[:, :, ::-1].copy()).unsqueeze(0).cuda())[-1].sigmoid()[0, 0].cpu().numpy()
        matte = cv2.resize(pred, (w, h), interpolation=cv2.INTER_LINEAR)
        person = cv2.imread(os.path.join(work, f"{stem}_person.png"), cv2.IMREAD_GRAYSCALE)
        if person is None or person.max() == 0:
            print(stem, "no person mask; skipped")
            continue
        gate = cv2.GaussianBlur(cv2.dilate(person, k).astype(np.float32) / 255.0, (0, 0), 2)
        alpha = np.clip(matte * gate, 0, 1)[..., None]
        out = (bgr.astype(np.float32) * alpha + 255.0 * (1 - alpha)).astype(np.uint8)
        cv2.imwrite(os.path.join(out_dir, f"{stem}.png"), out)
        vis = [bgr, cv2.cvtColor((matte * 255).astype(np.uint8), cv2.COLOR_GRAY2BGR), out]
        rows.append(np.hstack([cv2.resize(v, (w // 2, h // 2)) for v in vis]))
        print(stem, "alpha mean", round(float(alpha.mean()), 3))
    if rows:
        cols = 2
        while len(rows) % cols:
            rows.append(np.full_like(rows[0], 255))
        sheet = np.vstack([np.hstack(rows[i : i + cols]) for i in range(0, len(rows), cols)])
        cv2.imwrite(os.path.join(os.path.dirname(out_dir.rstrip("/")), "mask_sheet.jpg"), sheet,
                    [cv2.IMWRITE_JPEG_QUALITY, 85])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["person", "matte"], required=True)
    ap.add_argument("--in-dir", required=True)
    ap.add_argument("--work", required=True)
    ap.add_argument("--out-dir")
    ap.add_argument("--lhmpp", default="/content/LHM-plusplus")
    ap.add_argument("--dilate-px", type=int, default=6)
    a = ap.parse_args()
    if a.stage == "person":
        stage_person(a.in_dir, a.work)
    else:
        stage_matte(a.in_dir, a.work, a.out_dir, a.lhmpp, a.dilate_px)


if __name__ == "__main__":
    main()
