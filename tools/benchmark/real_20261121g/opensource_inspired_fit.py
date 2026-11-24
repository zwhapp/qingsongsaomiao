#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""借鉴 PINTO0309/doc-dewarping (MIT, Kil2017 GCS) 与 mzucker/page_dewarp
(MIT, cubic sheet) 的核心思想，在 p64 上对比三种斜率场拟合：

  A. OLS 线性       —— 当前 DocumentGeometry.estimateFullPageTwist 的做法
  B. IRLS 线性      —— GCS 的迭代离群剔除 (Tukey biweight)
  C. IRLS 二次      —— cubic sheet 的低维参数化 + 离群剔除

场形式: dy = (a + b*r + c*r^2) * (x - w/2), r=y/(h-1)
真值口径: 行带一阶矩斜率 (row-band slope)，与之前 gain 扫描同口径。
"""
import cv2
import numpy as np

# p64 glyphSlopesK 实测点 (r, slope)，来自 jvmcheck --fpdiag
PTS = np.array([
    (0.167, +0.0112), (0.250, +0.0471), (0.290, +0.0367),
    (0.315, +0.0262), (0.365, +0.0159), (0.388, +0.0083),
    (0.410, +0.0036), (0.433, -0.0018), (0.454, -0.0080),
    (0.476, -0.0129), (0.498, -0.0144),
    (0.635, -0.0604), (0.718, -0.0190), (0.847, -0.0950),
])


def fit_ols(deg):
    r, s = PTS[:, 0], PTS[:, 1]
    return np.polyfit(r, s, deg)


def fit_irls(deg, iters=30, c_scale=4.685):
    """Tukey biweight IRLS。初值 OLS，逐步压低离群点权重。"""
    r, s = PTS[:, 0], PTS[:, 1]
    coef = np.polyfit(r, s, deg)
    w = np.ones(len(r))
    for _ in range(iters):
        resid = s - np.polyval(coef, r)
        mad = np.median(np.abs(resid - np.median(resid))) * 1.4826
        scale = max(mad, 1e-4)
        u = resid / (c_scale * scale)
        w = np.where(np.abs(u) < 1, (1 - u * u) ** 2, 0.0)
        if w.sum() < deg + 2:
            break
        A = np.vander(r, deg + 1)
        coef = np.linalg.lstsq(A * w[:, None], s * w, rcond=None)[0]
    return coef, w


def apply_field(gray, coef, gain=1.0):
    """施加场。coef 为 polyfit 顺序 [b, a] (1次) 或 [c, b, a] (2次)。"""
    h, w = gray.shape
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    r = yy / (h - 1.0)
    s = np.polyval(np.asarray(coef) * gain, r)
    dy = np.clip(s * (xx - w / 2.0), -h * 0.12, h * 0.12)
    mapy = np.clip(yy + dy, 0, h - 1).astype(np.float32)
    return cv2.remap(gray, xx, mapy, cv2.INTER_LINEAR,
                     borderMode=cv2.BORDER_REPLICATE)


def band_slopes(gray):
    """行带列投影一阶矩斜率（真值口径）。"""
    h, w = gray.shape
    bin_ = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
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
        if bh < 8:
            continue
        band = bin_[b0:b1 + 1, :]
        colink = band.sum(0)
        xs = np.where(colink > 0)[0]
        if len(xs) < int(w * 0.4):
            continue
        ys = (band * np.arange(bh).reshape(-1, 1)).sum(0)[xs] / colink[xs]
        slope = np.polyfit(xs.astype(float), ys.astype(float), 1)[0]
        out.append(((b0 + b1) / 2.0 / h, slope))
    return out


def med(vals):
    vals = [v for v in vals if abs(v) < 0.5]
    return float(np.median(vals)) if vals else float('nan')


def residual(gray):
    sl = band_slopes(gray)
    up = med([s for y, s in sl if 0.15 < y < 0.45])
    dn = med([s for y, s in sl if y > 0.6])
    return up, dn


def main():
    gray = cv2.imread('fp_current_dwgray.png', 0)
    wps = cv2.resize(cv2.imread('wps_work.png', 0),
                     (gray.shape[1], gray.shape[0]), interpolation=cv2.INTER_AREA)
    print('baseline  raw   : up=%+.4f dn=%+.4f' % residual(gray))
    print('baseline  WPS   : up=%+.4f dn=%+.4f' % residual(wps))

    models = {}
    models['A OLS-1'] = (fit_ols(1), None)
    c2, w2 = fit_irls(1)
    models['B IRLS-1'] = (c2, w2)
    c3, w3 = fit_irls(2)
    models['C IRLS-2'] = (c3, w3)

    for name, (coef, wts) in models.items():
        print('\n%s coef=%s' % (name, np.round(coef, 5)))
        if wts is not None:
            print('  IRLS weights:', np.round(wts, 2))
        # 扫描 gain，找 |up|+|dn| 最小
        best = None
        for gain in np.arange(1.0, 2.21, 0.1):
            up, dn = residual(apply_field(gray, coef, gain))
            score = abs(up) + abs(dn)
            if best is None or score < best[0]:
                best = (score, gain, up, dn)
        print('  best gain=%.1f up=%+.4f dn=%+.4f score=%.4f' %
              (best[1], best[2], best[3], best[0]))
        # 与当前 Kotlin 场对照（s0=0.0754 s1=-0.2612，polyfit 顺序）
        if name == 'A OLS-1':
            for gain in (1.0, 1.46):
                up, dn = residual(apply_field(gray, [0.0754, -0.2612 * gain / 1.46], gain))
                print('  kotlin-field gain=%.2f up=%+.4f dn=%+.4f' % (gain, up, dn))


if __name__ == '__main__':
    main()
