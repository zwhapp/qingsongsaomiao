# -*- coding: utf-8 -*-
"""剔除「页面级检测 artifact」后的纯识别质量 A/B（只诊断）。

背景：bw_vs_gray_diag 发现 b02 行20 右半在整页 OCR 中未检出，但把该行单独裁条
就能完整识别 —— 说明是 rapidocr 整页缩放后 DB 检测漏框，不是二值化质量差。
此脚本用**灰度图检测出的行坐标**逐行裁条识别，bw/gray 在完全相同的行上只比
「识别」不比「检测」。bw/gray 是同一张 Coons 输出的两种增强，几何逐像素对齐，
所以行坐标可直接复用。

用法：python row_ocr_ab.py --id bent02 [--verbose]
"""
import argparse
import os
import statistics
import sys

import cv2

HERE = os.path.dirname(os.path.abspath(__file__))
BENCH = os.path.dirname(HERE)
sys.path.insert(0, BENCH)
from ocr_util import ocr_lines, ocr_texts, normalize, cer  # noqa: E402
from bw_vs_gray_diag import SAMPLES, load  # noqa: E402


def row_bands(lines, h, pad):
    raw = []
    for t, s, bx in lines:
        ys = [p[1] for p in bx]
        raw.append((int(min(ys)), int(max(ys)), t))
    raw.sort()
    heights = [y1 - y0 for y0, y1, _ in raw if y1 - y0 > 0]
    medh = statistics.median(heights) if heights else 40
    out = []
    for i, (y0, y1, t) in enumerate(raw):
        y0 = max(y0 - pad, 0)
        y1 = min(y1 + pad, h)
        # 与相邻行取中线切分，防止裁条混入邻行
        if i + 1 < len(raw):
            y1 = min(y1, (raw[i + 1][0] + raw[i + 1][1]) // 2)
        if i > 0:
            y0 = max(y0, (raw[i - 1][0] + raw[i - 1][1]) // 2)
        if y1 - y0 < 8 or y1 - y0 > medh * 3:
            continue
        out.append((y0, y1, t))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--id", required=True, choices=sorted(SAMPLES))
    ap.add_argument("--pad", type=int, default=20)
    ap.add_argument("--verbose", action="store_true")
    args = ap.parse_args()

    bw, gray, _wps = load(args.id)
    # bw/gray 出自同一 Coons 输出，但两种模式的最终输出分辨率归一略有差异
    # （bw 4026×2124 / gray 4000×2110），统一到 bw 尺寸再逐行裁条。
    if bw.shape != gray.shape:
        gray = cv2.resize(gray, (bw.shape[1], bw.shape[0]), interpolation=cv2.INTER_AREA)
    h = bw.shape[0]
    ref_lines = ocr_lines(gray)
    bands = row_bands(ref_lines, h, args.pad)
    print(f"=== {args.id}  有效行={len(bands)}  (灰度整页检出 {len(ref_lines)} 行) ===")

    def recognize(img):
        parts, empties = [], 0
        for y0, y1, _ in bands:
            txts = ocr_texts(img[y0:y1, :])
            if not txts:
                empties += 1
                parts.append("")
            else:
                parts.append(normalize("".join(txts)))
        return parts, empties

    parts_g, e_g = recognize(gray)
    parts_b, e_b = recognize(bw)
    hyp_g, hyp_b = "".join(parts_g), "".join(parts_b)
    print(f"  gray: {len(hyp_g):4d}字 空行{e_g}   bw: {len(hyp_b):4d}字 空行{e_b}"
          f"   (bw 相对灰度 CER={cer(hyp_g, hyp_b):.4f})")
    if args.verbose:
        for i, (y0, y1, gt) in enumerate(bands):
            if parts_g[i] != parts_b[i]:
                print(f"  [行{i:02d} y{y0}-{y1}] gray:{parts_g[i][:40]}")
                print(f"                     bw  :{parts_b[i][:40]}")


if __name__ == "__main__":
    main()
