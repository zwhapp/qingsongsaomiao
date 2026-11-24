#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""弧度诊断：对每条行带取逐列墨的一阶矩 y(x)，拟合二次 y=c0+c1*x+c2*x²。

c2 = 弧度（像素^-1），转成"行带宽度上的端点落差"更好读：
  sag = c2 * (W/2)^2  （行带左右端相对中心的垂直落差，像素）

对比 raw / 当前场 gain1.5 / WPS，看下半页弧度是否真的存在。
口径注意：WPS 是最终二值成品，我们是 preenh 灰度，尺度需 resize 一致。
"""
import cv2
import numpy as np


def band_curvatures(gray, min_h=8, min_w_frac=0.4):
    h, w = gray.shape
    bin_ = cv2.adaptiveThreshold(
        gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY_INV, 31, 10).astype(np.float32)
    rowink = bin_.sum(1)
    thr = max(rowink.mean() * 0.5, 1.0) if rowink.mean() > 0 else 1.0
    rows = np.where(rowink > thr)[0]
    bands = []
    if len(rows):
        st = pr = rows[0]
        for y in rows[1:]:
            if y - pr <= 2:
                pr = y
            else:
                bands.append((st, pr))
                st = pr = y
        bands.append((st, pr))
    out = []
    for b0, b1 in bands:
        bh = b1 - b0 + 1
        if bh < min_h:
            continue
        band = bin_[b0:b1 + 1, :]
        colink = band.sum(0)
        xs = np.where(colink > 0)[0]
        if len(xs) < int(w * min_w_frac) or len(xs) < 20:
            continue
        ys = (band * np.arange(bh).reshape(-1, 1)).sum(0)[xs] / colink[xs]
        # 二次拟合：y = c0 + c1*x + c2*x^2，x 归一化到 [-1,1] 便于读 sag
        xn = (xs - xs.mean()) / (xs.max() - xs.min() + 1e-9) * 2.0
        co = np.polyfit(xn, ys, 2)
        c2 = co[0]
        slope = co[1]
        out.append({
            'r': (b0 + b1) / 2.0 / h,
            'c2': c2,
            'slope': slope / ((xs.max() - xs.min()) / 2.0 + 1e-9),  # 回到原始斜率量纲
            'sag': c2,  # xn∈[-1,1]，端点相对顶点落差≈c2
            'bh': bh,
        })
    return out


def report(name, gray):
    sl = band_curvatures(gray)
    print('\n=== %s ===' % name)
    for d in sl:
        print('  r=%.3f sag=%+.4f slope=%+.4f bh=%d' %
              (d['r'], d['sag'], d['slope'], d['bh']))
    up = [d['sag'] for d in sl if 0.15 < d['r'] < 0.45]
    dn = [d['sag'] for d in sl if d['r'] > 0.6]
    print('  >> upper sag med=%+.4f (n=%d) | lower sag med=%+.4f (n=%d)' %
          (np.median(up) if up else float('nan'), len(up),
           np.median(dn) if dn else float('nan'), len(dn)))
    return sl


def main():
    raw = cv2.imread('dump_p64_dwgray.png', 0)
    new = cv2.imread('v45d_p64_out.png', 0)
    old = cv2.imread('fp_current_out.png', 0)
    wps = cv2.imread('wps_work.png', 0)
    if new is not None:
        new = cv2.resize(new, (raw.shape[1], raw.shape[0]), interpolation=cv2.INTER_AREA)
    if old is not None:
        old = cv2.resize(old, (raw.shape[1], raw.shape[0]), interpolation=cv2.INTER_AREA)
    if wps is not None:
        wps = cv2.resize(wps, (raw.shape[1], raw.shape[0]), interpolation=cv2.INTER_AREA)
    report('RAW dwgray', raw)
    if old is not None:
        report('OLD v80 out', old)
    if new is not None:
        report('NEW gain1.5 out', new)
    if wps is not None:
        report('WPS', wps)


if __name__ == '__main__':
    main()
