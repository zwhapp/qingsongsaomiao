# -*- coding: utf-8 -*-
"""端到端验证「顶部局部弯曲场」：不测曲率，直接 warp + OCR 看 CER。

场：dy(x,y) = -A · env(y) · (u² - 1/3)，u=(2x/W-1)，env(y)=exp(-(y/(σ·H))²)
  · (u²-1/3) 在 u=0 为 -1/3（中间）、u=±1 为 +2/3（两端）
  · A>0：中间 dy=+A/3（下移）、两端 dy=-2A/3（上移）→ 压平「中间下沉」型弧线
  · 只在顶部 y<σ·H 生效，指数衰减，中下部≈0（不伤已拉平的行）

用法：python top_bend_sweep.py --img <preenh> --id pair10
"""
import argparse
import json
import os
import sys

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
BENCH = os.path.dirname(HERE)
sys.path.insert(0, BENCH)
from ocr_util import ocr_lines, cer, normalize  # noqa: E402


def make_field(h, w, A, sigma, center_ny=0.10):
    """返回 mapY（相对位移已加 y），mapX。"""
    ys = np.arange(h, dtype=np.float32)[:, None]
    xs = np.arange(w, dtype=np.float32)[None, :]
    ny = ys / max(1, h - 1)
    u = (2 * xs / max(1, w - 1)) - 1.0
    env = np.exp(-((ny - center_ny) / sigma) ** 2)
    dy = -A * env * (u * u - 1.0 / 3.0)
    mapX = np.repeat(xs, h, axis=0).astype(np.float32) if False else np.tile(xs, (h, 1)).astype(np.float32)
    mapY = (np.tile(ys, (1, w)) + dy).astype(np.float32)
    return mapX, mapY


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--img", required=True)
    ap.add_argument("--id", required=True)
    ap.add_argument("--sigmas", nargs="+", type=float, default=[0.10, 0.15, 0.22])
    ap.add_argument("--amps", nargs="+", type=float, default=[-60, -30, 0, 30, 60, 90])
    a = ap.parse_args()
    img = cv2.imread(a.img)
    h, w = img.shape[:2]
    m = json.load(open(os.path.join(HERE, "manifest.json"), encoding="utf-8"))
    gt = {s["id"]: (s.get("gt_text_manual") or "") for s in m["samples"]}[a.id]
    base = "".join(t for t, _, _ in ocr_lines(img, 0.5))
    print(f"{a.id} baseline CER={cer(gt, base):.4f} chars={len(normalize(base))} img={w}x{h}")
    print(f"{'sigma':>6} {'A':>5} {'CER':>7} {'chars':>5}")
    for sig in a.sigmas:
        for A in a.amps:
            mx, my = make_field(h, w, A, sig)
            out = cv2.remap(img, mx, my, cv2.INTER_LINEAR,
                            borderMode=cv2.BORDER_CONSTANT, borderValue=(255, 255, 255))
            txt = "".join(t for t, _, _ in ocr_lines(out, 0.5))
            print(f"{sig:6.2f} {A:+5.0f} {cer(gt, txt):7.4f} {len(normalize(txt)):5d}")
            cv2.imwrite(os.path.join(HERE, "_glare_gate_work",
                        f"bend_{a.id}_s{int(sig*100)}_a{int(A)}.png"), out)


if __name__ == "__main__":
    main()
