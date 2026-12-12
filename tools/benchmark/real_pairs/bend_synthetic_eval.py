# -*- coding: utf-8 -*-
"""合成弯页 + 弯曲场修复：验证场对「顶部中间下沉」畸变的普适性。

对平直页 preenh 施加畸变 dy = +B·env(y)·(u²-1/3)（与修复场反号），
造出受控弯页；再用修复场 dy=-A·env·(u²-1/3) 修回，看 CER 是否单调恢复。

若修复收益随 B 单调增、且能恢复到接近未弯基线 → 场抓的是真实畸变类型，非 p10 偶然。

用法：python bend_synthetic_eval.py
"""
import json
import os
import sys

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
BENCH = os.path.dirname(HERE)
sys.path.insert(0, BENCH)
from ocr_util import ocr_lines, cer  # noqa: E402

SIG, CTR = 0.15, 0.10


def warp_field(img, A, B_zero=255):
    h, w = img.shape[:2]
    ys = np.arange(h, dtype=np.float32)[:, None]
    xs = np.arange(w, dtype=np.float32)[None, :]
    mx = np.tile(xs, (h, 1)).astype(np.float32)
    base = np.tile(ys, (1, w))
    u = (2 * xs / (w - 1)) - 1.0
    env = np.exp(-((ys / (h - 1) - CTR) / SIG) ** 2)
    my = (base - A * h * env * (u * u - 1.0 / 3.0)).astype(np.float32)
    return cv2.remap(img, mx, my, cv2.INTER_LINEAR,
                     borderMode=cv2.BORDER_CONSTANT, borderValue=(B_zero,) * 3)


def main():
    m = json.load(open(os.path.join(HERE, "manifest.json"), encoding="utf-8"))
    gt = {s["id"]: (s.get("gt_text_manual") or "") for s in m["samples"]}
    # 三种页型：正文清晰 p12、表格 p11、反光 p13
    for pid in ["pair12", "pair11", "pair13", "pair16"]:
        p = os.path.join(BENCH, "bw_dump", pid + "_preenh.jpg")
        if not os.path.exists(p):
            p = os.path.join(BENCH, "bw_dump", pid + "_preenh.png")
        img = cv2.imread(p)
        if img is None:
            print(pid, "MISSING")
            continue
        g = gt[pid]

        def C(im):
            return cer(g, "".join(t for t, _, _ in ocr_lines(im, 0.5)))

        base = C(img)
        print(f"\n=== {pid}  baseline CER={base:.4f} ===")
        print(f"{'B(畸变)':>8} {'弯后':>7} {'修A=B':>7} {'修A=2B':>7} {'修A=0.0225':>10}")
        for B in [0.011, 0.0225, 0.034, 0.05]:
            bent = warp_field(img, -B)  # 反号造弯
            cb = C(bent)
            c1 = C(warp_field(bent, B))       # 完全修复
            c2 = C(warp_field(bent, 2 * B))   # 过矫
            c3 = C(warp_field(bent, 0.0225))  # 固定 A
            print(f"{B:8.4f} {cb:7.4f} {c1:7.4f} {c2:7.4f} {c3:10.4f}")


if __name__ == "__main__":
    main()
