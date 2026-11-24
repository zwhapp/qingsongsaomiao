#!/usr/bin/env python
# -*- coding: utf-8 -*-
import sys, cv2, numpy as np, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from proto_two_pass import ink_mask, split_long_bands, text_range
from proto_curve2 import curv_metric, apply_curve
D = os.path.dirname(os.path.abspath(__file__))
G = cv2.imread(os.path.join(D, 'dump_p64_dwgray.png'), 0)
h, w = G.shape
ink = ink_mask(G)
bands = split_long_bands(ink, valley_rel=0.45)
rng = text_range(ink, bands)
u0, l0, nu0, nl0, prof = curv_metric(G, bands, rng)
ys = np.array([p[0] for p in prof])
cs = np.array([p[1] for p in prof])
print(f'原始 n={len(prof)} 上={u0:.5f} 下={l0:.5f}')
for trim in [False, True]:
    yy, cc = ys, cs
    if trim:
        p0 = np.polyfit(yy, cc, 2)
        res = np.abs(np.polyval(p0, yy) - cc)
        keep = res < np.median(res)*2.5 + 1
        yy, cc = yy[keep], cc[keep]
    p2 = np.polyfit(yy, cc, 2)
    cf = np.polyval(p2, ys)
    print(f'二次({"剔离群" if trim else "全点"}) coeff={p2} maxc={np.max(np.abs(cf)):.1f}')
    prof2 = [(float(ys[i]), float(cf[i]), prof[i][2], prof[i][3]) for i in range(len(prof))]
    for st in [0.8, 1.0]:
        out, mx = apply_curve(G, prof2, st)
        b2 = split_long_bands(ink_mask(out), valley_rel=0.45)
        r2 = text_range(ink_mask(out), b2)
        u1, l1, nu1, nl1, _ = curv_metric(out, b2, r2)
        tag = f'quad{int(trim)}_st{st}'
        cv2.imwrite(os.path.join(D, f'curve2_{tag}.png'), out)
        print(f'   st={st}: 上={u0:.5f}->{u1:.5f} 下={l0:.5f}->{l1:.5f} '
              f'总改善={(1-(u1+l1)/(u0+l0))*100:+.0f}%')
