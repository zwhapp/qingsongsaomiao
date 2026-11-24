# -*- coding: utf-8 -*-
"""复刻 ScanEnhancer.removeBorderBands 判据，扫描样本，评估放宽 innerArc 高度上限的影响。

用法：python scan_criteria.py <h_ratio> [图片...]
  h_ratio: innerArc 的 ch/h 上限（现网 0.05，候选 0.08）
输出：每张图命中的组件（判据名 + bbox + 长宽比 + 填充率），以及墨占比变化。
"""
import os
import sys

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
POOL = [
    ("WPS黄金1", r"../real_orientation/wps1.jpg"),
    ("WPS黄金2", r"../real_orientation/wps2.jpg"),
    ("WPS黄金3", r"../real_orientation2/wps3.jpg"),
    ("p36市场", "p36.jpg"),
    ("p46橡胶", "p46.jpg"),
    ("旧输出-市场", r"../real_enhance/app_market.jpg"),
    ("旧输出-橡胶", r"../real_enhance/app_rubber.jpg"),
]


def scan(path, h_ratio):
    img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        return None
    # app 输出已是二值图；未二值化的黄金页按 Otsu 反相（墨=1）
    if len(np.unique(img)) > 8:
        _, img = cv2.threshold(img, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    ink = (img < 128).astype(np.uint8)
    h, w = ink.shape
    n, lab, st, _ = cv2.connectedComponentsWithStats(ink, 8)
    hits = []
    for i in range(1, n):
        x, y, cw, ch, area = st[i]
        if cw == 0 or ch == 0:
            continue
        touches = x == 0 or y == 0 or x + cw >= w or y + ch >= h
        fill = area / float(cw * ch)
        tag = None
        if (not touches and cw >= w * 0.20 and ch <= h * h_ratio
                and fill <= 0.30 and area >= w * h * 0.0005):
            tag = "innerArc"
        elif (not touches and ch >= h * 0.12 and cw <= w * 0.012
              and fill <= 0.85 and area >= w * h * 0.0003):
            tag = "innerVert"
        if tag:
            hits.append((tag, x, y, cw, ch, area, fill))
    # 贴边弧判据（与 Kotlin 一致）
    for i in range(1, n):
        x, y, cw, ch, area = st[i]
        if cw == 0 or ch == 0:
            continue
        touches = x == 0 or y == 0 or x + cw >= w or y + ch >= h
        if not touches:
            continue
        fill = area / float(cw * ch)
        curved = fill <= 0.92
        rules = {
            "topArc": y == 0 and cw >= w * 0.20 and ch <= h * 0.04 and area >= w * h * 0.0005 and curved,
            "bottomArc": y + ch >= h and cw >= w * 0.20 and ch <= h * 0.04 and area >= w * h * 0.0005 and curved,
            "leftArc": x == 0 and ch >= h * 0.15 and cw <= w * 0.02 and area >= w * h * 0.0002 and curved,
            "rightArc": x + cw >= w and ch >= h * 0.15 and cw <= w * 0.02 and area >= w * h * 0.0002 and curved,
            "horizBand": area >= w * h * 0.005 and cw >= w * 0.95 and ch >= h * 0.005,
            "vertBand": area >= w * h * 0.005 and ch >= h * 0.95 and cw >= w * 0.005,
        }
        for k, v in rules.items():
            if v:
                hits.append((k, x, y, cw, ch, area, fill))
                break
    return w, h, int(ink.sum()), hits


def main():
    h_ratio = float(sys.argv[1]) if len(sys.argv) > 1 else 0.05
    paths = sys.argv[2:] or None
    pool = [(n, os.path.join(HERE, p)) for n, p in POOL]
    if paths:
        pool = [(os.path.basename(p), p) for p in paths]
    print("innerArc 高度上限 = %.3f H" % h_ratio)
    for name, p in pool:
        r = scan(p, h_ratio)
        if r is None:
            print("%-10s MISSING" % name)
            continue
        w, h, ink, hits = r
        print("== %s  %dx%d ink=%d 命中 %d 项" % (name, w, h, ink, len(hits)))
        for tag, x, y, cw, ch, area, fill in hits:
            print("   %-9s bbox=(%d,%d,%d,%d) w%%=%.3f h%%=%.3f fill=%.2f area=%d"
                  % (tag, x, y, cw, ch, cw / w, ch / h, fill, area))


if __name__ == "__main__":
    main()
