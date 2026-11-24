#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""第三程曲率校正的批量回归：8页 v75 preenh + 新样本，检查触发率/改善/破坏。"""
import cv2, numpy as np, os, sys, glob
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from proto_two_pass import ink_mask, split_long_bands, text_range
from proto_curve2 import measure_row_curv
D = os.path.dirname(os.path.abspath(__file__))
V75 = os.path.join(os.path.dirname(D), 'real_20261120f')


def load_work(path, H=1200):
    im = cv2.imread(path, 0)
    if im is None:
        return None
    return cv2.resize(im, (int(im.shape[1]*H/im.shape[0]), H))


def profile(im):
    ink = ink_mask(im)
    bands = split_long_bands(ink, valley_rel=0.45)
    rng = text_range(ink, bands)
    return measure_row_curv(im, bands, rng)


def curv_stats(prof, H, W):
    up = [abs(p[1])/W for p in prof if p[0] < H*0.5]
    lo = [abs(p[1])/W for p in prof if p[0] >= H*0.5]
    return (np.median(up) if up else 0, np.median(lo) if lo else 0, len(up), len(lo))


def pass3(im, prof, strength=1.0, poly_deg=3, maxc_ratio=0.02):
    """第三程：c(y) 多项式拟合 → dy = -c(y)*(1-u^2)。返回 (out, maxc, 触发布尔)。"""
    H, W = im.shape
    if len(prof) < 6:
        return im.copy(), 0, False
    ys = np.array([p[0] for p in prof], float)
    cs = np.array([p[1] for p in prof], float)
    p = np.polyfit(ys, cs, poly_deg)
    res = np.abs(np.polyval(p, ys) - cs)
    keep = res <= np.median(res)*3 + 1
    if keep.sum() < 6:
        return im.copy(), 0, False
    p = np.polyfit(ys[keep], cs[keep], poly_deg)
    cf = np.polyval(p, np.arange(H)) * strength
    maxc = max(2.0, H*maxc_ratio)
    trigger_mag = np.percentile(np.abs(cf), 90)
    if trigger_mag < 3.0:  # 曲率 <3px 不触发
        return im.copy(), 0, False
    x0 = int(np.median([q[2] for q in prof]))
    x1 = int(np.median([q[3] for q in prof]))
    u = (np.arange(W)-(x0+x1)/2)/max(1, (x1-x0)/2)
    shape = np.clip(1-u*u, 0, 1)
    mapX = np.tile(np.arange(W, dtype=np.float32), (H, 1))
    mapY = np.empty((H, W), np.float32)
    for x in range(W):
        dy = np.clip(-cf*shape[x], -maxc, maxc)
        mapY[:, x] = np.clip(np.arange(H)+dy, 0, H-1).astype(np.float32)
    out = cv2.remap(im, mapX, mapY, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    return out, float(np.max(np.abs(cf))), True


if __name__ == '__main__':
    targets = []
    for pg in ['p36', 'p46', 'p47', 'p48', 'p58', 'p59', 'p60', 'p61', 'p62']:
        g = os.path.join(V75, f'v75_{pg}_preenh.png')
        if not os.path.exists(g):
            g = os.path.join(V75, f'v73new_{pg}_preenh.png')
        if os.path.exists(g):
            targets.append((pg, g))
    targets.append(('p64new', os.path.join(D, 'dump_p64_out.png')))

    print(f"{'页面':8s} {'n行':>4s} {'上曲率':>9s} {'下曲率':>9s} {'触发':>5s} {'maxc':>6s} {'上after':>9s} {'下after':>9s} {'改善':>7s}")
    for pg, path in targets:
        im = load_work(path)
        if im is None:
            print(f'{pg}: 缺失'); continue
        H, W = im.shape
        prof = profile(im)
        u0, l0, nu, nl = curv_stats(prof, H, W)
        out, maxc, trig = pass3(im, prof)
        if trig:
            prof2 = profile(out)
            u1, l1, _, _ = curv_stats(prof2, H, W)
            imp = (1-(u1+l1)/(u0+l0))*100 if (u0+l0) > 0 else 0
            # 采纳闸门：综合改善≥20% 且上半页不恶化超过 30%
            up_ok = u1 <= u0 * 1.3
            accept = imp >= 20 and up_ok
            if not accept:
                u1, l1, imp = u0, l0, 0
            flag = 'ACCEPT' if accept else 'reject'
        else:
            u1, l1, imp, flag = u0, l0, 0, '-'
        print(f'{pg:8s} {len(prof):4d} {u0:9.5f} {l0:9.5f} {str(trig):>5s} {maxc:6.1f} '
              f'{u1:9.5f} {l1:9.5f} {imp:+6.0f}% {flag}')
