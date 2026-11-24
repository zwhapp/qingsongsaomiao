#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""二次行基线场 d(x,r)=a+b*r+c*r^2，用改进bands，验证曲率改善。"""
import cv2, numpy as np, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from proto_two_pass import ink_mask, split_long_bands, text_range, curvature_score
D = os.path.dirname(os.path.abspath(__file__))
G = cv2.imread(os.path.join(D, 'dump_p64_dwgray.png'), cv2.IMREAD_GRAYSCALE)
h, w = G.shape
STRIPS = 18


def estimate_quad_field(ink, bands):
    H, W = ink.shape
    n = len(bands)
    rng = text_range(ink, bands)
    if rng is None:
        return None
    edges = [int(W*j/STRIPS) for j in range(STRIPS+1)]
    cen = np.full((n, STRIPS), np.nan)
    for i, (y0, y1) in enumerate(bands):
        bh = y1-y0
        if bh < 6:
            continue
        for j in range(STRIPS):
            sx0, sw = edges[j], edges[j+1]-edges[j]
            if sw < 8:
                continue
            if edges[j+1] < rng[0]-W*0.02 or sx0 > rng[1]+W*0.02:
                continue
            rs = ink[y0:y1, sx0:sx0+sw].sum(axis=1)
            tot = rs.sum()
            if tot >= 0.05*sw*bh:
                cen[i, j] = (rs*np.arange(bh)).sum()/tot + y0
    base = np.nanmedian(cen, axis=1)
    if np.isfinite(base).sum() < 6:
        return None
    a = np.zeros(STRIPS); b = np.zeros(STRIPS); c = np.zeros(STRIPS); ok = np.zeros(STRIPS, bool)
    for j in range(STRIPS):
        idx = [i for i in range(n) if np.isfinite(cen[i, j]) and np.isfinite(base[i])]
        if len(idx) < 6:
            continue
        z = np.array(idx, float)
        d = np.array([cen[i, j]-base[i] for i in idx])
        M = np.vstack([np.ones_like(z), z, z*z]).T
        coef = np.linalg.lstsq(M, d, rcond=None)[0]
        c[j], b[j], a[j] = coef
        ok[j] = True
    if ok.sum() < 3:
        return None
    for j in range(STRIPS):
        if ok[j]:
            continue
        l = j-1
        while l >= 0 and not ok[l]:
            l -= 1
        r = j+1
        while r < STRIPS and not ok[r]:
            r += 1
        if l >= 0 and r < STRIPS:
            t = (j-l)/(r-l)
            a[j] = a[l]*(1-t)+a[r]*t; b[j] = b[l]*(1-t)+b[r]*t; c[j] = c[l]*(1-t)+c[r]*t
        elif l >= 0:
            a[j], b[j], c[j] = a[l], b[l], c[l]
        elif r < STRIPS:
            a[j], b[j], c[j] = a[r], b[r], c[r]
    a2 = np.zeros(STRIPS); b2 = np.zeros(STRIPS); c2 = np.zeros(STRIPS)
    for j in range(STRIPS):
        j0, j1 = max(0, j-1), min(STRIPS-1, j+1)
        a2[j] = a[j0]*.25+a[j]*.5+a[j1]*.25
        b2[j] = b[j0]*.25+b[j]*.5+b[j1]*.25
        c2[j] = c[j0]*.25+c[j]*.5+c[j1]*.25
    lim = max(2.0, H*0.04)
    bLim = 2*lim/max(1, n-1)
    cLim = lim/max(1, (n-1)**2)
    a2 = np.clip(a2, -lim, lim)
    b2 = np.clip(b2, -bLim, bLim)
    c2 = np.clip(c2, -cLim, cLim)
    return a2, b2, c2, max(1, n-1)


def apply_quad(src, a, b, c, rows, quad_gain=1.0):
    H, W = src.shape
    ax = np.zeros(W); bx = np.zeros(W); cx = np.zeros(W)
    for x in range(W):
        p = x/W*STRIPS-0.5
        j0 = int(np.floor(np.clip(p, 0, STRIPS-1))); j1 = min(STRIPS-1, j0+1); t = np.clip(p-j0, 0, 1)
        ax[x] = a[j0]*(1-t)+a[j1]*t
        bx[x] = b[j0]*(1-t)+b[j1]*t
        cx[x] = (c[j0]*(1-t)+c[j1]*t)*quad_gain
    mapX = np.tile(np.arange(W, dtype=np.float32), (H, 1))
    mapY = np.empty((H, W), np.float32)
    r = np.arange(H)/(H-1)*rows
    for x in range(W):
        ty = np.arange(H) + ax[x] + bx[x]*r + cx[x]*r*r
        mapY[:, x] = np.clip(ty, 0, H-1).astype(np.float32)
    return cv2.remap(src, mapX, mapY, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


if __name__ == '__main__':
    ink = ink_mask(G)
    curv0 = curvature_score(G)
    for rel in [0.45, 0.5]:
        bands = split_long_bands(ink, valley_rel=rel)
        f = estimate_quad_field(ink, bands)
        if f is None:
            print(f'rel={rel} 场估计失败'); continue
        a, b, c, rows = f
        print(f'rel={rel} bands={len(bands)} rows={rows} |a|={np.median(np.abs(a)):.2f} '
              f'|b|={np.median(np.abs(b)):.3f} |c|={np.median(np.abs(c)):.5f}')
        for gain in [0.5, 1.0, 2.0]:
            out = apply_quad(G, a, b, c, rows, gain)
            curv1 = curvature_score(out)
            cv2.imwrite(os.path.join(D, f'quadfield_rel{rel}_g{gain}.png'), out)
            print(f'   gain={gain}: 曲率 {curv0*100:.3f}%->{curv1*100:.3f}% '
                  f'改善={(1-curv1/curv0)*100:+.0f}%')
