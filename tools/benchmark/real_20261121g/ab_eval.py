#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""逐行拉直 A/B 严格三方对照：同一行带测量口径比较 off/on/WPS。
唯一可信标准仍是肉眼并排图；此处量化只作辅助，固定同一单元避免口径漂移。"""
import cv2, numpy as np, os
D = os.path.dirname(os.path.abspath(__file__))

def rd(n):
    p = os.path.join(D, n)
    im = cv2.imread(p, cv2.IMREAD_GRAYSCALE)
    print('load', n, None if im is None else im.shape)
    return im

files = {'off': 'ab_rc_off.png', 'on': 'ab_rc_on.png', 'wps': 'wps.jpg'}
imgs = {k: rd(v) for k, v in files.items()}
imgs = {k: v for k, v in imgs.items() if v is not None}
if len(imgs) < 2:
    raise SystemExit('missing A/B images')

Href = 1400
def rs(im):
    return cv2.resize(im, (int(im.shape[1]*Href/im.shape[0]), Href), interpolation=cv2.INTER_AREA)
R = {k: rs(v) for k, v in imgs.items()}
h, w = next(iter(R.values())).shape

def bands_and_slopes(im):
    ink = (im < 150).astype(np.uint8) * 255
    kw = max(9, w // 80)
    r = cv2.morphologyEx(ink, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (kw, 1)))
    r = cv2.morphologyEx(r, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (1, 3)))
    n, lab, stats, cent = cv2.connectedComponentsWithStats(r, 8)
    out = []
    for i in range(1, n):
        x, y, ww, wh, area = stats[i]
        if ww > w * 0.30 and 6 <= wh <= 55 and area > 250:
            y0 = max(0, y - 4); y1 = min(h, y + wh + 4)
            sub = (im[y0:y1, :] < 150).astype(float)
            mass = sub.sum(0)
            cols = np.where(mass > 0)[0]
            cols = cols[(cols >= x) & (cols <= x + ww)]
            if len(cols) < 40:
                continue
            ys = np.arange(y0, y1, dtype=float)
            cen = (sub[:, cols] * ys[:, None]).sum(0) / np.maximum(mass[cols], 1e-6)
            xx = cols.astype(float)
            lo, hi = xx.min(), xx.max()
            L = xx < lo + 0.28 * (hi - lo); Rr = xx > lo + 0.72 * (hi - lo)
            if L.sum() < 6 or Rr.sum() < 6:
                continue
            xl, xr = np.median(xx[L]), np.median(xx[Rr])
            yl, yr = np.median(cen[L]), np.median(cen[Rr])
            out.append(((y + y + wh) / 2.0, (yr - yl) / (xr - xl)))
    return out

for k in R:
    bs = bands_and_slopes(R[k])
    low = [abs(s) for y, s in bs if y > h * 0.45]
    up = [abs(s) for y, s in bs if y <= h * 0.45]
    lowmed = float(np.median(low)) if low else 0.0
    upp90 = float(np.percentile(low, 90)) if low else 0.0
    upmed = float(np.median(up)) if up else 0.0
    print(f'{k:4s} bands={len(bs):3d} low_n={len(low):2d} '
          f'low_med={lowmed:.4f} low_p90={upp90:.4f} up_med={upmed:.4f}')

order = [k for k in ['off', 'on', 'wps'] if k in R]
ya, yb, W = int(h * 0.42), h, 560
def crop(im, y0):
    return cv2.resize(im[y0:yb, :], (W, int((yb - y0) * W / w)), interpolation=cv2.INTER_AREA)
for fn, y0 in [('ab_fourway_bottom.png', ya), ('ab_zoom_bottom.png', int(h * 0.62))]:
    C = [crop(R[k], y0) for k in order]
    Hs = C[0].shape[0]
    sep = np.full((Hs, 8), 160, np.uint8)
    cmp = C[0]
    for x in C[1:]:
        cmp = np.hstack([cmp, sep, x])
    cv2.imwrite(os.path.join(D, fn), cmp)
    print('saved', fn, 'panels:', '+'.join(order))
