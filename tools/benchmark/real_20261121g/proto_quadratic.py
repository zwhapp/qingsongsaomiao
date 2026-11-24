#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""原型：把行基线场从线性 d=a+b*i 扩展为二次 d=a+b*i+c*i^2，验证下半页曲率补偿。"""
import cv2, numpy as np, os, sys
from analyze2 import ink_mask, measure, stats

D = os.path.dirname(os.path.abspath(__file__))
STRIPS = 18
LINE_MAX_SHIFT_RATIO = 0.04


def smooth3(v):
    n = len(v)
    o = np.empty(n)
    for j in range(n):
        j0, j1 = max(0, j-1), min(n-1, j+1)
        o[j] = v[j0]*0.25 + v[j]*0.5 + v[j1]*0.25
    return o


def row_bands(ink):
    h, w = ink.shape
    if ink.dtype != np.bool_:
        ink = ink > 0
    proj = ink.sum(axis=1)
    thr = max(4.0, w*0.012)
    bands = []
    y = 0
    while y < h:
        if proj[y] > thr:
            y0 = y
            while y < h and proj[y] > thr:
                y += 1
            if 6 <= y-y0 <= h*0.10:
                bands.append((y0, y))
        else:
            y += 1
    return bands


def text_col_range(ink, bands, min_ratio=0.30):
    h, w = ink.shape
    cols = np.zeros(w, dtype=np.int32)
    for (y0, y1) in bands:
        cols += ink[y0:y1, :].sum(axis=0).astype(np.int32)
    if cols.max() <= 0:
        return None
    thr = max(3, int(cols.max()*min_ratio))
    gap = max(8, int(w*0.015))
    best = (-1, -1)
    i = 0
    while i < w:
        if cols[i] > thr:
            last, j = i, i
            while j < w:
                if cols[j] > thr:
                    last, j = j, j+1
                else:
                    k = j
                    while k < w and k-last <= gap and cols[k] <= thr:
                        k += 1
                    if k < w and cols[k] > thr:
                        j = k
                    else:
                        break
            if best[0] < 0 or last-i > best[1]-best[0]:
                best = (i, last)
            i = max(j, i+1)
        else:
            i += 1
    return best if best[0] >= 0 else None


def estimate_quad(gray, use_quad=True):
    h, w = gray.shape
    ink = ink_mask(gray) > 0
    bands = row_bands(ink)
    n = len(bands)
    if n < 6:
        return None
    rng = text_col_range(ink, bands)
    if rng is None:
        return None
    edges = [int(w*j/STRIPS) for j in range(STRIPS+1)]
    cen = np.full((n, STRIPS), np.nan)
    for i, (y0, y1) in enumerate(bands):
        bh = y1-y0
        if bh < 6:
            continue
        for j in range(STRIPS):
            sx0, sw = edges[j], edges[j+1]-edges[j]
            if sw < 8:
                continue
            if edges[j+1] < rng[0]-w*0.02 or sx0 > rng[1]+w*0.02:
                continue
            rs = ink[y0:y1, sx0:sx0+sw].sum(axis=1)
            total = rs.sum()
            if total >= 0.05*sw*bh:
                cen[i, j] = (rs*np.arange(bh)).sum()/total + y0
    base = np.nanmedian(cen, axis=1)
    a = np.zeros(STRIPS); b = np.zeros(STRIPS); c = np.zeros(STRIPS)
    for j in range(STRIPS):
        idx = [i for i in range(n) if not np.isnan(cen[i, j]) and not np.isnan(base[i])]
        if len(idx) < 6:
            continue
        z = np.array(idx, dtype=float) - (n-1)/2.0
        d = np.array([cen[i, j]-base[i] for i in idx])
        if use_quad:
            M = np.vstack([np.ones_like(z), z, z*z]).T
            A, B, C = np.linalg.lstsq(M, d, rcond=None)[0]
        else:
            M = np.vstack([np.ones_like(z), z]).T
            A, B = np.linalg.lstsq(M, d, rcond=None)[0]
            C = 0.0
        m = (n-1)/2.0
        a[j] = A - B*m + C*m*m
        b[j] = B - 2*C*m
        c[j] = C
    # 缺失条带插值
    for arr in (a, b, c):
        for j in range(STRIPS):
            if not np.isfinite(arr[j]) or (arr[j] == 0 and j > 0 and j < STRIPS-1 and False):
                pass
    a, b, c = smooth3(a), smooth3(b), smooth3(c)
    lim = max(2.0, h*LINE_MAX_SHIFT_RATIO)
    a = np.clip(a, -lim, lim)
    bLim = 2*lim/max(1, n-1)
    b = np.clip(b, -bLim, bLim)
    cLim = lim/(max(1, n-1)**2)
    c = np.clip(c, -cLim, cLim)
    return dict(a=a, b=b, c=c, strips=STRIPS, rows=max(1, n-1), n=n)


def apply_field(gray, f):
    h, w = gray.shape
    s = 1.0
    ax = np.zeros(w); bx = np.zeros(w); cx = np.zeros(w)
    for x in range(w):
        p = x/w*f['strips'] - 0.5
        j0 = int(np.floor(np.clip(p, 0, f['strips']-1)))
        j1 = min(f['strips']-1, j0+1)
        t = np.clip(p-j0, 0, 1)
        ax[x] = (f['a'][j0]*(1-t)+f['a'][j1]*t)*s
        bx[x] = (f['b'][j0]*(1-t)+f['b'][j1]*t)*s
        cx[x] = (f['c'][j0]*(1-t)+f['c'][j1]*t)*s
    maxAbs = np.max(np.abs(ax)+np.abs(bx)*f['rows']+np.abs(cx)*f['rows']**2)
    pad = min(h//2, int(np.ceil(maxAbs))+4)
    mapX = np.tile(np.arange(w, dtype=np.float32), (h, 1))
    mapY = np.empty((h, w), dtype=np.float32)
    yy = np.arange(h, dtype=np.float64)
    for x in range(w):
        ri = yy/(h-1)*f['rows']
        ty = yy + ax[x] + bx[x]*ri + cx[x]*ri*ri
        mapY[:, x] = np.clip(ty, 0, h-1).astype(np.float32)
    out = cv2.remap(gray, mapX, mapY, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    return out, maxAbs, pad


if __name__ == '__main__':
    name = sys.argv[1] if len(sys.argv) > 1 else 'app'
    img = cv2.imread(os.path.join(D, name+'.jpg'), cv2.IMREAD_GRAYSCALE)
    print(f"### {name} 原始:")
    _, rows0 = measure(os.path.join(D, name+'.jpg'))
    stats(rows0, img.shape[0], name+' 原始')
    for quad in (False, True):
        f = estimate_quad(img, use_quad=quad)
        if f is None:
            print(f"  {'二次' if quad else '线性'}场: 估计失败")
            continue
        out, mx, pad = apply_field(img, f)
        tag = f"{name} {'二次' if quad else '线性'}"
        tmp = os.path.join(D, f'_tmp_{name}_{"q" if quad else "l"}.png')
        cv2.imwrite(tmp, out)
        _, rows1 = measure(tmp)
        print(f"\n### {tag} 场 maxShift={mx:.2f} rows={f['rows']} "
              f"|a|中位={np.median(np.abs(f['a'])):.3f} |b|中位={np.median(np.abs(f['b'])):.3f} "
              f"|c|中位={np.median(np.abs(f['c'])):.5f}")
        stats(rows1, img.shape[0], tag)
