# -*- coding: utf-8 -*-
"""折页竖线直度审计：纯竖线表格页的物理真值=每条竖线本应笔直。

折痕会让竖线弯曲。用逐行暗像素 x 位置跟踪每条竖线，量化 x(y) 的弯曲残差：
  - bend = 上部拟合斜率 vs 下部拟合斜率的差（V形折痕signature）
  - rms  = 竖线相对直线的偏离
WPS 若真把折页拉直，bend/rms 应下降。

不碰 app，纯审计。
"""
import cv2
import numpy as np

IMGS = {
    "IMG1_654Z_原图?": "C:/Users/zwhco/.workbuddy/clipboard-images/clipboard-2026-11-24T06-30-44-654Z-d18254fb.jpg",
    "IMG2_657Z_WPS?": "C:/Users/zwhco/.workbuddy/clipboard-images/clipboard-2026-11-24T06-30-44-657Z-5ef204e9.jpg",
}


def audit(path):
    im = cv2.imread(path, 0)
    if im is None:
        return None
    h, w = im.shape
    # 只取中间 80% 宽、上下各 35%~92% 高（避黑边/裁切线）
    x0, x1 = int(w * 0.08), int(w * 0.92)
    y0, y1 = int(h * 0.35), int(h * 0.92)
    roi = im[y0:y1, x0:x1]
    # 竖线：二值取暗像素，按列统计"暗占比"，峰值即竖线中心
    bw = (roi < 150).astype(np.uint8)
    colscore = bw.mean(axis=0)
    # 找峰（间距>=6px）
    peaks = []
    for x in range(2, len(colscore) - 2):
        if colscore[x] >= colscore[x - 1] and colscore[x] > colscore[x + 1] and colscore[x] > 0.25:
            if not peaks or x - peaks[-1] >= 6:
                peaks.append(x)
    # 每条峰：逐行在 ±3px 内取最暗列，跟踪 x(y)
    bends, rmss = [], []
    rh, rw = bw.shape
    band = max(8, rh // 10)
    rows = np.linspace(band, rh - band, 40).astype(int)
    for px in peaks:
        xs = []
        for y in rows:
            seg = bw[y, max(0, px - 3):px + 4]
            idx = np.where(seg == 1)[0]
            if len(idx) == 0:
                xs.append(np.nan)
            else:
                xs.append(px - 3 + idx[np.argmin(idx)] if len(idx) else np.nan)
        xs = np.array(xs, float)
        good = ~np.isnan(xs)
        if good.sum() < 25:
            continue
        yy = rows[good]
        xv = xs[good]
        # 上下半段各线性拟合，斜率差=bend
        mid = len(yy) // 2
        if mid < 5 or len(yy) - mid < 5:
            continue
        s1 = np.polyfit(yy[:mid], xv[:mid], 1)[0] if mid >= 2 else 0
        s2 = np.polyfit(yy[mid:], xv[mid:], 1)[0] if len(yy) - mid >= 2 else 0
        bends.append(abs(s2 - s1))
        # 整体直线偏离
        a, b = np.polyfit(yy, xv, 1)
        rmss.append(float(np.sqrt(np.mean((xv - (a * yy + b)) ** 2))))
    return dict(nlines=len(peaks), nvalid=len(bends),
                bend_med=float(np.median(bends)) if bends else -1,
                rms_med=float(np.median(rmss)) if rmss else -1,
                bend_p90=float(np.percentile(bends, 90)) if bends else -1)


for tag, p in IMGS.items():
    r = audit(p)
    print("%-18s %s" % (tag, r))
