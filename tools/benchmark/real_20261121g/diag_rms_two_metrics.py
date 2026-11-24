#!/usr/bin/env py
# -*- coding: utf-8 -*-
"""分离 rms 的两个来源：
  口径A（列级字顶）：每列在行上方条带取最黑像素 y → 首末连线 → rms
  口径B（字符级顶部）：单字连通域 bbox 顶 y → 首末字连线 → rms

若 A 大 B 小：rms 主要来自二值化字顶断裂/竖线污染（测量噪声）。
若 A、B 都大：真实几何残差，需继续调场（但按铁律几何已到位，应避免）。
"""
import cv2
import numpy as np
import os

D = os.path.dirname(os.path.abspath(__file__))
FILES = {
    'OLD': 'dump_p64_out.png',
    'NEW': 'lac6_rawangle_angtable_p2_out.png',
    'WPS': 'aligned_wps.png',
}
H = 1200


def load(name):
    g = cv2.imread(os.path.join(D, FILES[name]), cv2.IMREAD_GRAYSCALE)
    s = H / g.shape[0]
    return cv2.resize(g, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)


def rows_by_glyph(g, label):
    """用单字连通域按 y 聚类成行，返回 [(ymid, xs, tops, n)]"""
    h, w = g.shape
    bw = cv2.threshold(g, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)[1]
    n, lab, stats, cents = cv2.connectedComponentsWithStats(bw, 8)
    glyphs = []
    for i in range(1, n):
        x, y, ww, bh, area = stats[i]
        if bh <= 0:
            continue
        ar = ww / bh
        if area < 8 or ar < 0.35 or ar > 3.0:
            continue
        if bh < 5 or bh > 30:
            continue
        if y <= h * 0.05 or y + bh >= h * 0.98:
            continue
        glyphs.append((cents[i][0], y, ww, bh))
    if not glyphs:
        return []
    order = np.argsort([p[1] for p in glyphs])
    gx = [glyphs[i][0] for i in order]
    gy = [glyphs[i][1] for i in order]
    groups, st = [], 0
    for k in range(1, len(gy)):
        if gy[k] - gy[k - 1] > 8.0:
            groups.append(list(range(st, k)))
            st = k
    groups.append(list(range(st, len(gy))))
    out = []
    for grp in groups:
        if len(grp) < 8:
            continue
        xs = np.array([gx[i] for i in grp])
        tops = np.array([gy[i] for i in grp], dtype=np.float64)
        xmin, xmax = xs.min(), xs.max()
        if xmax - xmin < w * 0.32:
            continue
        out.append(dict(ymid=float(tops.mean() + 8), xs=xs, tops=tops,
                        xmin=float(xmin), xmax=float(xmax), n=len(grp)))
    out.sort(key=lambda r: r['ymid'])
    return out


def line_rms(xs, ys):
    """首末连线 → 其余点相对连线偏差的 rms 与角度(度)"""
    if len(xs) < 4:
        return None
    i0, i1 = int(np.argmin(xs)), int(np.argmax(xs))
    x0, x1 = xs[i0], xs[i1]
    y0, y1 = ys[i0], ys[i1]
    if x1 - x0 < 1e-3:
        return None
    ang = np.degrees(np.arctan2(y1 - y0, x1 - x0))
    line = y0 + (y1 - y0) / (x1 - x0) * (xs - x0)
    dev = ys - line
    return ang, float(np.sqrt(np.mean(dev ** 2))), float(np.abs(dev).max()), len(xs)


def col_top(g, y0, y1, xmin, xmax):
    """列级字顶：条带内每列最黑像素 y（阈值相对该行自适应）"""
    h, w = g.shape
    y0, y1 = max(0, int(y0)), min(h, int(y1))
    x0, x1 = max(0, int(xmin)), min(w, int(xmax))
    strip = g[y0:y1, x0:x1]
    if strip.size == 0:
        return None
    # 用该行局部 Otsu，避免整页阈值受装订暗块影响
    t = cv2.threshold(strip, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)[0]
    ink = strip < t
    top = np.full(strip.shape[1], np.nan)
    for c in range(strip.shape[1]):
        ys = np.where(ink[:, c])[0]
        if len(ys):
            top[c] = y0 + ys[0]
    v = ~np.isnan(top)
    if v.sum() < 20:
        return None
    return x0 + np.where(v)[0].astype(float), top[v]


results = {}
for nm in FILES:
    g = load(nm)
    rows = rows_by_glyph(g, nm)
    h, w = g.shape
    # 目标行：下半页最后一段第一行 —— 取 y>0.55H 中 xmin 最大（缩进）且非最后一行的候选
    lower = [r for r in rows if r['ymid'] > h * 0.55 and r['ymid'] < h * 0.96]
    print('\n=== %s  rows=%d lower=%d ===' % (nm, len(rows), len(lower)))
    for r in lower:
        mB = line_rms(r['xs'], r['tops'])
        mA = None
        ct = col_top(g, r['ymid'] - 30, r['ymid'] - 2, r['xmin'], r['xmax'])
        if ct:
            mA = line_rms(ct[0], ct[1])
        fmt = lambda m: ('ang=%+.2f rms=%.1f max=%.1f n=%d' % m) if m else '-'
        print('  y=%4.0f x=[%4.0f,%4.0f] n=%2d | B %s | A %s' %
              (r['ymid'], r['xmin'], r['xmax'], r['n'], fmt(mB), fmt(mA)))
    results[nm] = (g, rows, lower)

# 生成候选目标行放大图（各面板下半页）
vis = []
for nm in FILES:
    g, rows, lower = results[nm]
    y0 = int(g.shape[0] * 0.62)
    crop = g[y0:, :]
    crop = cv2.resize(crop, None, fx=1.6, fy=1.6, interpolation=cv2.INTER_CUBIC)
    vv = cv2.cvtColor(crop, cv2.COLOR_GRAY2BGR)
    cv2.putText(vv, nm, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 220), 2)
    for r in lower:
        yy = int((r['ymid'] - y0) * 1.6)
        if 0 <= yy < vv.shape[0]:
            cv2.line(vv, (0, yy), (vv.shape[1], yy), (0, 180, 0), 1)
            cv2.putText(vv, '%d' % r['ymid'], (vv.shape[1] - 60, yy - 3),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 180, 0), 1)
    vis.append(vv)
hmax = max(v.shape[0] for v in vis)
vis = [cv2.copyMakeBorder(v, 0, hmax - v.shape[0], 0, 0, cv2.BORDER_CONSTANT, value=(255, 255, 255)) for v in vis]
cv2.imwrite(os.path.join(D, 'diag_rows_lower.png'), np.hstack(vis))
print('\nwrote diag_rows_lower.png')
