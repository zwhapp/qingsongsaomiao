#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
前置链消融：normalize(背景除法) + flattenResidual(二级平坦化) 逐级拆解。
纯 Python/OpenCV 复刻端侧同款函数，输入 preenh，输出灰度直接 OCR CER。
不碰 app / jvmcheck 源码。用于定位「掉点在哪一级、增益降到多少能追平原图」。

用法：
  python prechain_ab.py --ids pair10 pair11 pair13 --json _glare_gate_work/prechain_ab.json
"""
import argparse
import json
import os
import sys

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))  # tools/benchmark
from ocr_util import ocr_texts, cer, normalize as ocrnorm

PREENH = os.path.join(HERE, "..", "bw_dump")


# ---- 端侧同款：estimateBackgroundAt ----
def estimate_bg(src, edge, kdiv, kmax, sigma_div):
    longest = max(src.shape[1], src.shape[0])
    scaled = longest > edge
    if scaled:
        f = edge / longest
        small = cv2.resize(src, None, fx=f, fy=f, interpolation=cv2.INTER_AREA)
    else:
        small = src.copy()
    sl = max(small.shape[1], small.shape[0])
    k = min(max(sl // kdiv, 31), kmax)
    if k % 2 == 0:
        k += 1
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    sigma = max(k / sigma_div, 3.0)
    if small.ndim == 3:
        ch = cv2.split(small)
        ch = [cv2.GaussianBlur(cv2.morphologyEx(c, cv2.MORPH_CLOSE, kernel), (0, 0), sigma) for c in ch]
        small = cv2.merge(ch)
    else:
        small = cv2.GaussianBlur(cv2.morphologyEx(small, cv2.MORPH_CLOSE, kernel), (0, 0), sigma)
    if scaled:
        out = cv2.resize(small, (src.shape[1], src.shape[0]), interpolation=cv2.INTER_LINEAR)
    else:
        out = small
    return np.maximum(out, 1)


def divide_norm(src):
    """第一级背景除法：dst = src/bg*255。bg 用端侧同款参数。"""
    bg = estimate_bg(src, 1000, 12, 151, 6.0)
    if bg.dtype != np.float32:
        bg = bg.astype(np.float32)
    return np.clip(src.astype(np.float32) * 255.0 / np.maximum(bg, 1.0), 0, 255).astype(np.uint8)


def percentile8(gray, p):
    hist = np.bincount(gray.ravel(), minlength=256)
    target = gray.size * (p / 100.0)
    acc = 0
    for i in range(256):
        acc += int(hist[i])
        if acc >= target:
            return float(i)
    return 255.0


def flatten(src, max_gain=2.6):
    """第二级平坦化：gain = P85/local_field, clamp[1, max_gain]，只提亮。"""
    f32 = src.astype(np.float32)
    field = estimate_bg(f32, 600, 8, 151, 8.0)
    field_u8 = np.clip(field, 0, 255).astype(np.uint8)
    fg = cv2.cvtColor(field_u8, cv2.COLOR_BGR2GRAY) if field_u8.ndim == 3 else field_u8
    small = cv2.resize(fg, (160, 160), interpolation=cv2.INTER_AREA)
    p = percentile8(small, 85.0)
    if p <= 1.0:
        return src
    gain = p / np.maximum(field, 1.0)
    gain = np.clip(gain, 1.0, max_gain)
    out = f32 * gain
    return np.clip(out, 0, 255).astype(np.uint8)


def to_gray(img):
    return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img.copy()


def build_variants(preenh):
    """返回 [(name, gray图)]，只到前置链输出转灰度，不叠加提白/CLAHE/二值化。"""
    v = []
    v.append(("orig", to_gray(preenh)))
    div = divide_norm(preenh)
    v.append(("divide_only", to_gray(div)))
    v.append(("full_g26", to_gray(flatten(div, 2.6))))
    for g in (1.0, 1.15, 1.3, 1.5, 1.8, 2.0):
        v.append(("full_g%.2f" % g, to_gray(flatten(div, g))))
    # 只做二级平坦化（跳过背景除法）
    v.append(("flatonly_g26", to_gray(flatten(preenh, 2.6))))
    return v


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ids", nargs="+", default=["pair10", "pair11", "pair13"])
    ap.add_argument("--json", default=os.path.join(HERE, "_glare_gate_work", "prechain_ab.json"))
    args = ap.parse_args()

    manifest = json.load(open(os.path.join(HERE, "manifest.json"), encoding="utf-8"))
    gtmap = {s["id"]: (s.get("gt_text_manual") or "") for s in manifest["samples"]}

    results = {}
    for pid in args.ids:
        path = os.path.join(PREENH, pid + "_preenh.jpg")
        pre = cv2.imread(path)
        if pre is None:
            print("SKIP %s (no preenh)" % pid)
            continue
        gt = gtmap.get(pid, "")
        if not gt:
            print("SKIP %s (no GT)" % pid)
            continue
        print("\n=== %s  preenh=%s ===" % (pid, pre.shape))
        row = {}
        for name, gray in build_variants(pre):
            txt = "".join(ocr_texts(gray))
            c = cer(gt, txt)
            row[name] = {"cer": round(c, 4), "chars": len(ocrnorm(txt))}
            print("  %-14s CER=%.4f  chars=%d" % (name, c, len(ocrnorm(txt))))
        results[pid] = row

    os.makedirs(os.path.dirname(args.json), exist_ok=True)
    json.dump(results, open(args.json, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    print("\nsaved ->", args.json)


if __name__ == "__main__":
    main()
