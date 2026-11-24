# -*- coding: utf-8 -*-
"""量测原图里「正文列范围」「纸面左右台阶」「相邻页文字」的位置，用来定 quad 目标。

输出：
  · 正文列范围（墨迹列投影，按行带统计）
  · 纸面亮度列剖面（中段行 90 分位）上的左右台阶位置
  · 右侧「相邻页文字」的墨迹列起点
"""
import os
import sys

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))


def analyze(path):
    src = cv2.imread(path)
    gray = cv2.cvtColor(src, cv2.COLOR_BGR2GRAY)
    h, w = gray.shape
    print(f"\n===== {os.path.basename(path)} {w}x{h} =====")

    # ---- 墨迹：背景归一化 + 自适应二值 ----
    bg = cv2.medianBlur(gray, 61)
    norm = cv2.divide(gray, bg, scale=255)
    bw = cv2.adaptiveThreshold(norm, 255, cv2.ADAPTIVE_THRESH_MEAN_C,
                               cv2.THRESH_BINARY_INV, 41, 12)
    # 去掉过长/过宽的连通域（书脊线、边框）
    n, lab, st, _ = cv2.connectedComponentsWithStats(bw, 8)
    keep = np.zeros(n, np.uint8)
    for i in range(1, n):
        x, y, cw, ch, a = st[i]
        if ch > 0.08 * h and ch > 6 * max(cw, 1):
            continue
        if cw > 0.5 * w and ch < 4:
            continue
        if a < 12:
            continue
        keep[i] = 1
    ink = keep[lab] * 255
    col = (ink > 0).sum(axis=0).astype(np.float32)

    # 中段 60% 行，避免页眉页脚
    y0, y1 = int(h * 0.2), int(h * 0.8)
    colmid = (ink[y0:y1] > 0).sum(axis=0).astype(np.float32)
    print(f"[墨迹] 总像素={int((ink>0).sum())}  中段列峰值={colmid.max():.0f}")

    # 正文列：连续「列计数 >= 中段峰值 3%」的最长段
    thr = max(colmid.max() * 0.03, 2)
    on = colmid >= thr
    best = (0, -1)
    s = None
    for x in range(w):
        if on[x] and s is None:
            s = x
        elif not on[x] and s is not None:
            if x - s > best[1] - best[0]:
                best = (s, x - 1)
            s = None
    if s is not None and w - s > best[1] - best[0]:
        best = (s, w - 1)
    print(f"[正文列] 最长连续段 = {best[0]} .. {best[1]}  (宽 {best[1]-best[0]+1}, "
          f"占画幅 {(best[1]-best[0]+1)/w*100:.1f}%)")

    # 打印列投影分段（>1% 峰值的位置）
    seg_thr = max(colmid.max() * 0.01, 1)
    on2 = colmid >= seg_thr
    segs = []
    s = None
    for x in range(w):
        if on2[x] and s is None:
            s = x
        elif not on2[x] and s is not None:
            if x - s > 3:
                segs.append((s, x - 1))
            s = None
    if s is not None:
        segs.append((s, w - 1))
    print(f"[列段 ≥1%] {segs}")

    # ---- 纸面亮度剖面 ----
    prof = np.percentile(gray[y0:y1].astype(np.float32), 90, axis=0)
    profs = cv2.GaussianBlur(prof.reshape(1, -1), (0, 0), 6).ravel()
    print(f"[亮度剖面] 左端={profs[:8].round(1).tolist()} 右端={profs[-8:].round(1).tolist()}")
    # 找下降沿：从中间往两边找第一个比「纸面峰值」低 6% 的位置
    peak = np.percentile(profs, 90)
    print(f"          纸面峰值={peak:.1f}  98%={peak*0.98:.1f} 92%={peak*0.92:.1f} 85%={peak*0.85:.1f}")
    for x in range(8, w // 2):
        if profs[x] < peak * 0.90:
            print(f"          左侧首次跌破 90%: x={x} val={profs[x]:.1f}")
            break
    for x in range(w - 9, w // 2, -1):
        if profs[x] < peak * 0.90:
            print(f"          右侧首次跌破 90%: x={x} val={profs[x]:.1f}")
            break
    # 右侧逐点打印
    xs = list(range(int(w * 0.75), w, max(w // 80, 1)))
    print("          右侧采样:", [(x, round(float(profs[x]), 1)) for x in xs])

    # 存可视化
    vis = src.copy()
    cv2.line(vis, (best[0], 0), (best[0], h), (0, 0, 255), 3)
    cv2.line(vis, (best[1], 0), (best[1], h), (0, 0, 255), 3)
    out = os.path.join(HERE, "_cols_" + os.path.basename(path).replace(".jpg", ".png"))
    cv2.imwrite(out, vis)
    print("  可视化:", out)


if __name__ == "__main__":
    for p in (sys.argv[1:] or ["orig36.jpg", "orig46.jpg"]):
        analyze(p if os.path.isabs(p) else os.path.join(HERE, p))
