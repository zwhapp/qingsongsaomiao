# -*- coding: utf-8 -*-
"""离线复刻端侧 binarizeBlackWhite，定位 pair12 清晰页 CER 恶化。

口径：rapidocr + 人工真值，与 device_cer.py 一致。
输入：真机 ORIG(原图)模式 page_003 —— quad+warp+方向后、未增强，最接近二值化前的 raw bgr。
"""
import os
import sys
import json
import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from ocr_util import cer, ocr_texts, normalize

BASE = os.path.join(HERE, "real_pairs", "device_run", "exports")


def sharp_page(gray):
    small = cv2.resize(gray, (200, 200), interpolation=cv2.INTER_AREA)
    return float(small.std()), float(small.mean())


def binarize(gray, k_weak=0.22, k_strong=0.34, r=128.0,
             bridge=True, close_bridge=True, cc_min=4, win_div=65):
    g = gray.astype(np.float32)
    longest = max(gray.shape)
    win = int(np.clip(longest // win_div, 15, 201))
    if win % 2 == 0:
        win += 1
    mean = cv2.boxFilter(g, -1, (win, win))
    mean_sq = cv2.boxFilter(g * g, -1, (win, win))
    std = np.sqrt(np.maximum(mean_sq - mean * mean, 0))
    t_strong = mean * (1 - k_strong) + mean * std * (k_strong / r)
    t_weak = mean * (1 - k_weak) + mean * std * (k_weak / r)
    strong = (g < t_strong).astype(np.uint8) * 255
    weak = (g < t_weak).astype(np.uint8) * 255
    # 迟滞闭包：2 轮 dilate ∩ weak
    seed = strong.copy()
    for _ in range(2):
        grown = cv2.dilate(seed, np.ones((3, 3), np.uint8))
        grown = cv2.min(grown, weak)
        if cv2.countNonZero(grown) == cv2.countNonZero(seed):
            break
        seed = grown
    out = 255 - seed  # 纸255 墨0
    # CC 去噪（墨掩膜里小前景删掉）
    ink = (out == 0).astype(np.uint8)
    n, lab, stats, _ = cv2.connectedComponentsWithStats(ink, 8)
    for i in range(1, n):
        if stats[i, cv2.CC_STAT_AREA] < cc_min:
            ink[lab == i] = 0
    out = (1 - ink) * 255
    # 墨内微隙桥接（3x3 close 墨极性）
    if bridge:
        k3 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        if close_bridge:
            ink = cv2.morphologyEx((out == 0).astype(np.uint8), cv2.MORPH_CLOSE, k3)
        out = (1 - ink) * 255
    return out.astype(np.uint8)


def main():
    man = json.load(open(os.path.join(HERE, "real_pairs", "manifest.json"), encoding="utf-8"))
    gt = {s["id"]: (s.get("gt_text_manual") or "").strip() for s in man["samples"]}["pair12"]

    # 基线图
    bw = cv2.imread(os.path.join(BASE, "192.168.0.110_37759", "page_003.jpg"), 0)
    gray = cv2.imread(os.path.join(BASE, "192.168.0.110_37759_gray", "page_003.jpg"), 0)
    orig = cv2.imread(os.path.join(BASE, "192.168.0.110_37759_original", "page_003.jpg"), 0)

    def score(img):
        hyp = "".join(ocr_texts(cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)))
        return round(cer(gt, hyp), 3), len(normalize(hyp))

    print("sharp判据 std>=26 且 mean>=180:")
    for name, im in [("BW", bw), ("GRAY", gray), ("ORIG", orig)]:
        s, m = sharp_page(im)
        print("  %-5s std=%.1f mean=%.1f -> %s" % (name, s, m, "SHARP" if s >= 26 and m >= 180 else "normal"))
    print()

    print("基线 CER / 字数:")
    print("  BW真机  ", score(bw))
    print("  GRAY真机", score(gray))
    print("  ORIG真机", score(orig))
    print()

    # 对 ORIG 灰度跑不同参数
    print("对 ORIG 灰度复刻二值化（kWeak 扫描，kStrong=0.34, bridge=on）:")
    for kw in [0.08, 0.12, 0.15, 0.18, 0.22, 0.26, 0.30]:
        b = binarize(orig, k_weak=kw)
        print("  kWeak=%.2f -> %s  ink=%.3f" % (kw, score(b), float((b == 0).mean())))
    print()

    print("桥接/闭包消融（ORIG, kWeak=0.08）:")
    for bridge, close_bridge in [(False, False), (True, False), (True, True)]:
        b = binarize(orig, k_weak=0.08, bridge=bridge, close_bridge=close_bridge)
        print("  bridge=%d close=%d -> %s ink=%.3f" % (bridge, close_bridge, score(b), float((b == 0).mean())))


if __name__ == "__main__":
    main()
