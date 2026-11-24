# -*- coding: utf-8 -*-
"""去反光锚点参数扫描 —— 用 clean 逐像素真值调重映射锚点。

当前 glare.py 把高光掩膜内的低分位一律压到固定 40、高分位拉到 255，
是"最大化对比度"导向。体检(glare_truth_audit)证明 α=0.5 过冲(对比度
139 vs 真值 114)、3 个样本 MAE 恶化、肉眼看笔画过黑假墨。

本脚本把重映射锚点参数化，在 45 配对样本上扫参，三指标裁决：
  1) core MAE(越低越好，vs clean 真值)
  2) 墨恢复率(越高越好)
  3) 劣化样本数(MAE 增加>1，须尽量少)
检测/跳过逻辑完全不变，只改重映射 lo/hi 值域与分位。
"""
import os
import sys
import json
import itertools
import numpy as np
import cv2

HERE = os.path.dirname(os.path.abspath(__file__))
BENCH = os.path.normpath(os.path.join(HERE, ".."))
PROJ = os.path.normpath(os.path.join(BENCH, "..", ".."))
sys.path.insert(0, BENCH)
import glare as G  # noqa: E402

MANIFEST = os.path.join(BENCH, "glare_pairs", "glare_pairs_manifest.json")


def hi_mask(h, w, s):
    xx, yy = np.meshgrid(np.linspace(-1, 1, w), np.linspace(-1, 1, h))
    return np.exp(-(((xx - s["center"][0]) / s["sigma"]) ** 2 +
                    ((yy - s["center"][1]) / (s["sigma"] * 1.3)) ** 2))


def suppress_v2(gray, mask, lo_q, hi_q, lo_val, hi_val):
    """可调锚点的重映射。gray float32, mask 0/255。返回 out uint8 或 None(跳过)。"""
    sel = mask > 0
    vals = gray[sel]
    lo, hi = np.percentile(vals, [lo_q, hi_q])
    if hi - lo < G.MIN_RANGE:
        return None
    remapped = np.clip((gray - lo) * (hi_val - lo_val) / (hi - lo) + lo_val, 0, 255)
    ink_frac = float((remapped[sel] < 110).mean())
    if ink_frac > G.MAX_INK_FRAC:
        return None
    feather = cv2.GaussianBlur(mask, (0, 0), G.FEATHER).astype(np.float32) / 255.0
    out = np.clip(gray * (1 - feather) + remapped * feather, 0, 255).astype(np.uint8)
    return out


def load_all():
    with open(MANIFEST, encoding="utf-8") as fh:
        man = json.load(fh)
    data = []
    for s in man["samples"]:
        clean = cv2.imread(os.path.join(PROJ, s["base_path_rel"].replace("\\", "/")), 0)
        gl_bgr = cv2.imread(os.path.join(PROJ, s["file"].replace("\\", "/")))
        if clean is None or gl_bgr is None:
            continue
        gl = cv2.cvtColor(gl_bgr, cv2.COLOR_BGR2GRAY)
        mask, info = G.detect_glare_mask(gl_bgr)
        hi = hi_mask(*clean.shape, s)
        core = hi > 0.5
        ink = (clean < 128) & core
        data.append(dict(id=s["id"], alpha=s["alpha"], clean=clean, gl=gl,
                         mask=mask, det=info["applied"], core=core, ink=ink,
                         core_ink_n=int(ink.sum())))
    return data


def evaluate(data, lo_q, hi_q, lo_val, hi_val):
    maes, recs, bad = [], [], 0
    by_alpha = {0.5: [], 0.7: [], 0.9: []}
    for d in data:
        before = float(np.abs(d["gl"].astype(np.float32) -
                              d["clean"].astype(np.float32))[d["core"]].mean())
        if d["det"]:
            out = suppress_v2(d["gl"], d["mask"], lo_q, hi_q, lo_val, hi_val)
        else:
            out = None
        if out is None:
            after = before
        else:
            after = float(np.abs(out.astype(np.float32) -
                                 d["clean"].astype(np.float32))[d["core"]].mean())
        maes.append(after)
        by_alpha[d["alpha"]].append(after)
        if after > before + 1.0:
            bad += 1
        if d["core_ink_n"] > 5:
            o = out if out is not None else d["gl"]
            recs.append(float((o[d["ink"]] < 180).mean()))
    return dict(mae=float(np.mean(maes)), rec=float(np.mean(recs)), bad=bad,
                a05=float(np.mean(by_alpha[0.5])), a07=float(np.mean(by_alpha[0.7])),
                a09=float(np.mean(by_alpha[0.9])))


def main():
    data = load_all()
    # baseline = 当前固定锚点
    base = evaluate(data, 5.0, 95.0, 40.0, 255.0)
    print("BASE  cur(lo=40 hi=255 q5/95): mae=%.2f rec=%.3f bad=%d  a05=%.1f a07=%.1f a09=%.1f" %
          (base["mae"], base["rec"], base["bad"], base["a05"], base["a07"], base["a09"]))
    print("-" * 100)
    results = []
    for lo_val, hi_val, (lo_q, hi_q) in itertools.product(
            [40, 60, 80, 100, 120], [230, 245, 255], [(5, 95), (10, 90)]):
        r = evaluate(data, lo_q, hi_q, lo_val, hi_val)
        # 目标：MAE 降 + 墨恢复不退化 + 劣化少
        score = r["mae"] - 5.0 * max(0, base["rec"] - r["rec"]) + 0.5 * r["bad"]
        results.append((score, lo_val, hi_val, lo_q, hi_q, r))
    results.sort(key=lambda x: x[0])
    print("%-5s %-5s %-7s %8s %8s %6s %8s %8s %8s" %
          ("loVal", "hiVal", "q", "score", "MAE", "bad", "a05", "a07", "a09"))
    for score, lo_val, hi_val, lo_q, hi_q, r in results[:15]:
        print("%-5d %-5d %2d/%2d   %8.2f %8.2f %6d %8.1f %8.1f %8.1f" %
              (lo_val, hi_val, lo_q, hi_q, score, r["mae"], r["bad"],
               r["a05"], r["a07"], r["a09"]))
    print("baseline rec=%.3f" % base["rec"])


if __name__ == "__main__":
    main()
