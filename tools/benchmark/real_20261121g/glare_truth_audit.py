# -*- coding: utf-8 -*-
"""去反光硬真值体检 —— 用配对 clean 原图作逐像素真值量化 suppress_glare。

历史只测过"对比度"和"CER"（CER 对高光无区分度）。本脚本首次使用
45 配对样本的 clean 原图逐像素真值，回答一个从未回答过的问题：

    现有落地算法 suppress_glare 到底把高光区【恢复】了多少？
    有没有把某些样本改坏（MAE 反向变大）？

核心区掩膜由生成器参数(alpha/center/sigma)重建，【只用于评估】，
算法 suppress_glare 本身不读任何生成器参数。
"""
import os
import sys
import json
import numpy as np
import cv2

HERE = os.path.dirname(os.path.abspath(__file__))
BENCH = os.path.normpath(os.path.join(HERE, ".."))
PROJ = os.path.normpath(os.path.join(BENCH, "..", ".."))
sys.path.insert(0, BENCH)
from glare import suppress_glare  # noqa: E402

MANIFEST = os.path.join(BENCH, "glare_pairs", "glare_pairs_manifest.json")


def hi_mask(h, w, s):
    """仅评估用：重建生成器高光高斯掩膜。"""
    cx, cy, sigma = s["center"][0], s["center"][1], s["sigma"]
    xx, yy = np.meshgrid(np.linspace(-1, 1, w), np.linspace(-1, 1, h))
    return np.exp(-(((xx - cx) / sigma) ** 2 + ((yy - cy) / (sigma * 1.3)) ** 2))


def metrics(clean_g, glare_g, out_g, hi):
    """返回 (core_mae_before, core_mae_after, ink_recover_before, ink_recover_after,
    contrast_before, contrast_after, contrast_clean, noise_floor)"""
    core = hi > 0.5
    quiet = hi < 0.1
    f = lambda x: x.astype(np.float32)
    core_before = float(np.abs(f(glare_g) - f(clean_g))[core].mean())
    core_after = float(np.abs(f(out_g) - f(clean_g))[core].mean())
    noise_floor = float(np.abs(f(glare_g) - f(clean_g))[quiet].mean())
    # 墨像素恢复：clean 中 g<128 的像素，在核心区被抬亮后能否回到暗
    ink = (clean_g < 128) & core
    rec_before = float((glare_g[ink] < 180).mean()) if ink.sum() > 5 else -1
    rec_after = float((out_g[ink] < 180).mean()) if ink.sum() > 5 else -1
    # 对比度：核心区墨 p5 与纸 p95 的灰度差
    def contrast(g):
        v = g[core]
        if v.size < 10:
            return 0.0
        return float(np.percentile(v, 95) - np.percentile(v, 5))
    return (core_before, core_after, rec_before, rec_after,
            contrast(glare_g), contrast(out_g), contrast(clean_g), noise_floor)


def main():
    with open(MANIFEST, encoding="utf-8") as fh:
        man = json.load(fh)
    rows = []
    for s in man["samples"]:
        clean = cv2.imread(os.path.join(PROJ, s["base_path_rel"].replace("\\", "/")))
        gl = cv2.imread(os.path.join(PROJ, s["file"].replace("\\", "/")))
        if clean is None or gl is None:
            continue
        out, info = suppress_glare(gl)
        cg = cv2.cvtColor(clean, cv2.COLOR_BGR2GRAY)
        gg = cv2.cvtColor(gl, cv2.COLOR_BGR2GRAY)
        og = cv2.cvtColor(out, cv2.COLOR_BGR2GRAY)
        hi = hi_mask(*cg.shape, s)
        m = metrics(cg, gg, og, hi)
        rows.append(dict(id=s["id"], alpha=s["alpha"], applied=info["applied"],
                         skip=info.get("skip_reason", "-"), frac=info["frac"],
                         kept=s["info_kept"], m=m))

    print("=" * 100)
    print("%-8s %5s %6s %8s %8s %8s %9s %9s" %
          ("alpha", "n", "applied", "MAE↓", "MAE后", "改善%", "墨恢复前", "墨恢复后"))
    print("=" * 100)
    for a in [0.5, 0.7, 0.9]:
        sub = [r for r in rows if r["alpha"] == a]
        if not sub:
            continue
        ap = sum(r["applied"] for r in sub)
        b = np.mean([r["m"][0] for r in sub])
        af = np.mean([r["m"][1] for r in sub])
        rb = np.mean([r["m"][2] for r in sub if r["m"][2] >= 0])
        ra = np.mean([r["m"][3] for r in sub if r["m"][3] >= 0])
        imp = 100 * (1 - af / b) if b > 0 else 0
        print("%-8s %5d %6d %8.1f %8.1f %7.1f%% %9.2f %9.2f" %
              (a, len(sub), ap, b, af, imp, rb, ra))
    print("-" * 100)
    # 对比度分档
    print("%-8s %10s %10s %10s %10s" % ("alpha", "对比度前", "对比度后", "对比度clean", "噪声底"))
    for a in [0.5, 0.7, 0.9]:
        sub = [r for r in rows if r["alpha"] == a]
        if not sub:
            continue
        cb = np.mean([r["m"][4] for r in sub])
        ca = np.mean([r["m"][5] for r in sub])
        cc = np.mean([r["m"][6] for r in sub])
        nf = np.mean([r["m"][7] for r in sub])
        print("%-8s %10.1f %10.1f %10.1f %10.1f" % (a, cb, ca, cc, nf))
    print("=" * 100)
    # 劣化样本
    bad = [r for r in rows if r["m"][1] > r["m"][0] + 1.0]
    print("劣化样本(MAE 增加>1) n=%d" % len(bad))
    for r in sorted(bad, key=lambda x: x["m"][1] - x["m"][0], reverse=True)[:12]:
        print("  %-22s a=%.1f kept=%.2f applied=%s skip=%-16s MAE %.1f->%.1f  (+%.1f)" %
              (r["id"], r["alpha"], r["kept"], r["applied"], r["skip"],
               r["m"][0], r["m"][1], r["m"][1] - r["m"][0]))
    # 保存 JSON 证据
    outp = os.path.join(HERE, "glare_truth_audit.json")
    with open(outp, "w", encoding="utf-8") as fh:
        json.dump([dict(id=r["id"], alpha=r["alpha"], applied=r["applied"],
                        skip=r["skip"], m=r["m"]) for r in rows], fh, ensure_ascii=False, indent=1)
    print("saved", outp)


if __name__ == "__main__":
    main()
