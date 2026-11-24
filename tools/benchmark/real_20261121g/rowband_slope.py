#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""稳健下半页真值：行带列投影一阶矩斜率（非 Hough）。逐 gain 扫描。

做法（复刻 Kotlin rowCurvatureProfileK 的测量思路但只测斜率）：
1. 下半页二值化（Sauvola 简化：adaptiveThreshold block=31 c=10 on gray）
2. 水平投影找行带（每行墨量>阈值），合并间隔<=2行的带
3. 每个带内逐列取该带内墨的一阶矩 y 坐标 -> 列斜率序列
4. 带内左右半分别中值，全带 OLS 斜率；带高>=10px、宽>=40%W才计入
5. 下半页所有带斜率的中位数 = 该 gain 下的残余斜率（无量纲）
"""
import cv2, numpy as np
S0, S1 = 0.0754, -0.1789

def apply_linear(gray, s0, s1):
    h, w = gray.shape
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    r = yy / (h - 1.0)
    dy = np.clip((s0 + s1 * r) * (xx - w / 2.0), -h * 0.12, h * 0.12)
    mapy = np.clip(yy + dy, 0, h - 1).astype(np.float32)
    return cv2.remap(gray, xx, mapy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)

def band_slopes(gray, ylo=0.5):
    h, w = gray.shape
    bin_ = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                 cv2.THRESH_BINARY_INV, 31, 10).astype(np.float32)
    lo = int(h * ylo)
    rowink = bin_[lo:h, :].sum(1)
    thr = max(rowink.mean() * 0.5, 1.0) if rowink.mean() > 0 else 1.0
    rows = np.where(rowink > thr)[0]
    bands = []
    if len(rows):
        s = rows[0]; p = rows[0]
        for r_ in rows[1:]:
            if r_ - p <= 2: p = r_
            else: bands.append((s, p)); s = r_; p = r_
        bands.append((s, p))
    out = []
    for (b0, b1) in bands:
        bh = b1 - b0 + 1
        if bh < 8: continue
        band = bin_[lo+b0:lo+b1+1, :]
        colink = band.sum(0)
        xs = np.where(colink > 0)[0]
        if len(xs) < int(w * 0.4): continue
        # 逐列一阶矩 y（相对带顶），取列序列，OLS 斜率 = d(ybar)/dx
        ys = (band * np.arange(bh).reshape(-1,1)).sum(0)[xs] / colink[xs]
        if len(xs) < 20: continue
        slope = np.polyfit(xs.astype(float), ys.astype(float), 1)[0]
        out.append((lo + (b0+b1)/2.0, slope))
    return out

gray = cv2.imread('fp_current_dwgray.png', 0)
h, w = gray.shape
wps = cv2.resize(cv2.imread('wps_work.png', 0), (w,h), interpolation=cv2.INTER_AREA)
def med(s): 
    s=[x for x in s if abs(x)<0.5]
    return np.median(s) if s else float('nan')
for gain in [1.0, 1.3, 1.4, 1.5]:
    out = apply_linear(gray, S0*gain, S1*gain)
    sl = band_slopes(out)
    dn = [s for y,s in sl if y/h > 0.6]
    up = [s for y,s in sl if 0.15 < y/h < 0.45]
    print('gain=%.1f upper-med=%+.4f(n=%d) lower-med=%+.4f(n=%d)' % (
        gain, med(up), len(up), med(dn), len(dn)))
slw = band_slopes(wps)
print('WPS   upper-med=%+.4f(n=%d) lower-med=%+.4f(n=%d)' % (
    med([s for y,s in slw if y/h<0.45]), 0,
    med([s for y,s in slw if y/h>0.6]), len([s for y,s in slw if y/h>0.6])))
