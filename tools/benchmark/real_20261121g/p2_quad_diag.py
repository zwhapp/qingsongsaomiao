#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""P2 低维整体几何优化：二次全页场可行性诊断（离线，不碰 app）。

★ 背景：此前"二次场不如线性场"的结论是在【行带投影口径】上得出的，
  而该口径已被项目铁律明确证伪（会连入表格横线、被裁切/装订暗块污染）。
  唯一可信口径 = 单字连通域斜率（DocumentGeometry.glyphSlopesK）。
  本脚本严格复刻该口径，在可信口径上重新对比线性 vs 二次场。

场形式:  s(r) = s0 + s1*r + s2*r^2 ,  r = y/(h-1)   (归一化域)
          dy(x,y) = s(r) * (x - w/2)                  (与 applyLineTwist一致)
拟合域 = 采样域（铁律）：估计与施加都用 r=y/(h-1)。

输出：各样本的 (r,slope) 点、线性/二次拟合系数、残差(RMS/MAD)、
      以及二次项 s2 相对线性是否带来显著下降（防止为拟合而拟合）。
"""
import cv2
import numpy as np
import os

HERE = os.path.dirname(os.path.abspath(__file__))


def glyph_slopes(gray):
    """严格复刻 DocumentGeometry.glyphSlopesK。返回 [(r, slope), ...]。"""
    h, w = gray.shape
    if h < 60 or w < 60:
        return []
    bw = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)[1]
    n, labels, stats, cents = cv2.connectedComponentsWithStats(bw, 8)
    gx, gy = [], []
    for i in range(1, n):
        x, y = stats[i, 0], stats[i, 1]
        bwI, bh, area = stats[i, 2], stats[i, 3], stats[i, 4]
        if bh <= 0:
            continue
        ar = bwI / bh
        if area < 8.0 or ar < 0.35 or ar > 3.0:
            continue
        if bh < 5.0 or bh > 30.0:
            continue
        if y <= h * 0.05 or y + bh >= h * 0.98:
            continue
        gx.append(cents[i, 0]); gy.append(cents[i, 1])
    if len(gx) < 20:
        return []
    order = sorted(range(len(gy)), key=lambda k: gy[k])
    xs = np.array([gx[o] for o in order])
    ys = np.array([gy[o] for o in order])
    # 按 y 聚类成行：相邻字中心 y 差 > 8px 断行
    groups = []
    start = 0
    for k in range(1, len(ys)):
        if ys[k] - ys[k - 1] > 8.0:
            groups.append(list(range(start, k)))
            start = k
    groups.append(list(range(start, len(ys))))
    out = []
    for g in groups:
        if len(g) < 8:
            continue
        xv, yv = xs[g], ys[g]
        if xv.max() - xv.min() < w * 0.32:
            continue
        n_ = len(g)
        sx, sy = xv.sum(), yv.sum()
        sxx = (xv * xv).sum(); sxy = (xv * yv).sum()
        den = n_ * sxx - sx * sx
        if abs(den) < 1e-9:
            continue
        k = (n_ * sxy - sx * sy) / den
        yMid = sy / n_
        out.append((yMid / (h - 1.0), k))
    return out


def robust_fit(r, s, deg, iters=30, c=4.685):
    """Tukey biweight IRLS，抗表格离群行。返回 coef(np.polyfit序)、weights。"""
    coef = np.polyfit(r, s, deg)
    w = np.ones(len(r))
    for _ in range(iters):
        resid = s - np.polyval(coef, r)
        mad = np.median(np.abs(resid - np.median(resid))) * 1.4826
        scale = max(mad, 1e-5)
        u = resid / (c * scale)
        w = np.where(np.abs(u) < 1, (1 - u * u) ** 2, 0.0)
        if w.sum() < deg + 2:
            break
        A = np.vander(r, deg + 1)
        coef = np.linalg.lstsq(A * w[:, None], s * w, rcond=None)[0]
    return coef, w


def residual_stats(coef, r, s, w=None):
    resid = s - np.polyval(coef, r)
    if w is None:
        w = np.ones(len(r))
    keep = w > 1e-6
    rr = resid[keep]
    if len(rr) == 0:
        return float('nan'), float('nan')
    rms = float(np.sqrt(np.mean(rr ** 2)))
    mad = float(np.median(np.abs(rr - np.median(rr))) * 1.4826)
    return rms, mad


def analyze(path, tag):
    gray = cv2.imread(path, 0)
    if gray is None:
        print("  [skip] cannot read", path)
        return
    pts = glyph_slopes(gray)
    if len(pts) < 6:
        print("  [%s] only %d glyph rows, skip" % (tag, len(pts)))
        return
    r = np.array([p[0] for p in pts])
    s = np.array([p[1] for p in pts])
    print("\n=== %s  (%dx%d)  glyph rows=%d ===" % (tag, gray.shape[1], gray.shape[0], len(pts)))
    for rr, ss in sorted(zip(r, s)):
        print("  r=%.3f  s=%+.4f" % (rr, ss))
    c1, w1 = robust_fit(r, s, 1)
    c2, w2 = robust_fit(r, s, 2)
    rms1, mad1 = residual_stats(c1, r, s, w1)
    rms2, mad2 = residual_stats(c2, r, s, w2)
    print("  linear  coef=[%.4f %.4f]  RMS=%.5f MAD=%.5f  (s0=%.4f s1=%.4f)"
          % (c1[1], c1[0], rms1, mad1, c1[1], c1[0]))
    print("  quad    coef=[%.4f %.4f %.4f]  RMS=%.5f MAD=%.5f  (s2=%.4f)"
          % (c2[0], c2[1], c2[2], rms2, mad2, c2[0]))
    print("  ---> RMS %.5f -> %.5f (%.1f%%),  MAD %.5f -> %.5f (%.1f%%)"
          % (rms1, rms2, 100 * (rms1 - rms2) / max(rms1, 1e-9),
             mad1, mad2, 100 * (mad1 - mad2) / max(mad1, 1e-9)))


def main():
    samples = [
        ("up2_up2_dwgray.png", "p2-pure-text-bent"),
        ("dump_p64_dwgray.png", "p64-table-keystone"),
        ("fp_current_dwgray.png", "fp-p64-current"),
        ("lac6_rawangle_angtable_p2_dwgray.png", "p2-after-angleTable"),
        ("sim83_sim83_p2_dwgray.png", "p2-sim83"),
    ]
    for fn, tag in samples:
        analyze(os.path.join(HERE, fn), tag)


if __name__ == '__main__':
    main()
