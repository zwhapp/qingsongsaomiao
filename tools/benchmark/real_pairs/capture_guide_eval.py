# -*- coding: utf-8 -*-
"""拍摄引导判据离线验证（与端侧 CaptureAdvisor 同算法）。

端侧 CaptureAdvisor.kt 的判据先在真实拍摄原图上试算，确认「只报真问题、不误报」，
再写进 app。本脚本是这套判据的离线对照实现，算法逐点对齐：

    降采样（最近邻，长边 200）→ 直方图/均值 → 高光掩膜(>250) → 最大连通块
    → Otsu 纸面掩膜 → 最大连通域 → 按优先级出单一提示

判据（依据本轮 21 张原图实测）：
    OVEREXPOSED  mean > 210                        p06=218 命中，其余 <=189
    GLARE        最大高光块 > 0.15% 且 中位 < 220   p14=1.05% / p15=0.91% 命中
    TOO_DARK     mean < 95                         无误报（最暗 p14=107）
    TOO_FAR      纸面占比 < 0.35                   无误报（最小 0.48）

被否掉的指标（不要再试）：
    - 高光「总占比」：p19/p20/p21 的零星亮点达 0.7~0.9%，与真高光 0.9% 重叠，无法分；
      改「最大连通块」后真高光 1.05% vs 误报最大 0.06%，相差 17 倍。
    - 倾斜：掩膜 PCA 把 p10 原图估成 23°，纯误报；管线本就有 quad 拉正。
    - 模糊：Laplacian 方差在 320px 上无区分度（自然图 665~15117，人造模糊 k3->k9 仅 1573->1196）。

用法：
    py -3.12 capture_guide_eval.py [--dir images]
"""
import argparse
import glob
import os
import sys

import cv2
import numpy as np

SPEC_HI = 250
GLARE_BLOB_MIN = 0.0015
HOT_MEAN = 220
DARK_MEAN = 95
BRIGHT_MEAN = 210
PAGE_FRAC_MIN = 0.35
TARGET_LONG = 200

HINT_TEXT = {
    "GLARE": "有反光：换个角度，或用手挡一下光源",
    "TOO_DARK": "画面偏暗：开灯或打开补光",
    "OVEREXPOSED": "画面过曝：避开强光直射",
    "TOO_FAR": "纸张太小：靠近一点再拍",
    "OK": "拍摄条件良好",
}


def otsu(hist, total):
    sum_all = float((np.arange(256) * hist).sum())
    sum_b = 0.0
    w_b = 0
    best = -1.0
    thr = 128
    for v in range(256):
        w_b += int(hist[v])
        if w_b == 0:
            continue
        w_f = total - w_b
        if w_f == 0:
            break
        sum_b += v * int(hist[v])
        m_b = sum_b / w_b
        m_f = (sum_all - sum_b) / w_f
        between = w_b * w_f * (m_b - m_f) ** 2
        if between > best:
            best = between
            thr = v
    return thr


def largest_component_frac(mask):
    sh, sw = mask.shape
    if not mask.any():
        return 0.0
    seen = np.zeros((sh, sw), bool)
    best = 0
    for y0 in range(sh):
        for x0 in range(sw):
            if not mask[y0, x0] or seen[y0, x0]:
                continue
            stack = [(y0, x0)]
            seen[y0, x0] = True
            area = 0
            while stack:
                cy, cx = stack.pop()
                area += 1
                for ny, nx in ((cy - 1, cx), (cy + 1, cx), (cy, cx - 1), (cy, cx + 1)):
                    if 0 <= ny < sh and 0 <= nx < sw and mask[ny, nx] and not seen[ny, nx]:
                        seen[ny, nx] = True
                        stack.append((ny, nx))
            if area > best:
                best = area
    return best / float(sh * sw)


def analyze(gray):
    h, w = gray.shape[:2]
    step = max(1, (max(h, w) + TARGET_LONG - 1) // TARGET_LONG)
    grid = gray[::step, ::step]
    hist = np.bincount(grid.ravel(), minlength=256)
    total = grid.size
    mean = int(grid.sum() // total)
    median = int(np.searchsorted(np.cumsum(hist), total // 2))

    glare_blob = largest_component_frac(grid > SPEC_HI)
    page_frac = largest_component_frac(grid > otsu(hist, total))

    if mean > BRIGHT_MEAN:
        hint = "OVEREXPOSED"
    elif glare_blob > GLARE_BLOB_MIN and median < HOT_MEAN:
        hint = "GLARE"
    elif mean < DARK_MEAN:
        hint = "TOO_DARK"
    elif page_frac < PAGE_FRAC_MIN:
        hint = "TOO_FAR"
    else:
        hint = "OK"
    return dict(mean=mean, glare=glare_blob, page=page_frac, hint=hint)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="images")
    args = ap.parse_args()

    files = sorted(glob.glob(os.path.join(args.dir, "*_orig.jpg")))
    if not files:
        print("没有找到原图：", args.dir)
        return 1

    print("%-14s %5s %8s %7s  %-11s %s" % ("样本", "mean", "glare块", "page", "提示", "给用户看的话"))
    rows = []
    for f in files:
        im = cv2.imread(f)
        if im is None:
            print(f, "读取失败")
            continue
        r = analyze(cv2.cvtColor(im, cv2.COLOR_BGR2GRAY))
        rows.append(r)
        print("%-14s %5d %8.4f %7.3f  %-11s %s" % (
            os.path.basename(f)[:14], r["mean"], r["glare"], r["page"],
            r["hint"], HINT_TEXT[r["hint"]]))

    print("\n=== 汇总 ===")
    warn = [r for r in rows if r["hint"] != "OK"]
    print("告警 %d/%d，无提示 %d" % (len(warn), len(rows), len(rows) - len(warn)))
    for r in warn:
        print("  %-11s mean=%d glare=%.4f page=%.3f" % (r["hint"], r["mean"], r["glare"], r["page"]))
    ok = [r for r in rows if r["hint"] == "OK"]
    print("glare 块 min(告警页) = %.4f" % (min(r["glare"] for r in warn) if warn else 0))
    print("glare 块 max(未告警页) = %.4f" % (max(r["glare"] for r in ok) if ok else 0))
    return 0


if __name__ == "__main__":
    sys.exit(main())
