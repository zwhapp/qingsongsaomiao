#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""从当前输出出发：测 c(y) 二次拟合，施加逐行曲率校正，目标 |c|<3px 且不破坏字符。"""
import cv2, numpy as np, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from proto_two_pass import ink_mask, split_long_bands, text_range
from proto_curve2 import measure_row_curv, curv_metric
D = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(D, 'dump_p64_out.png')


def load_work(path, H=1200):
    im = cv2.imread(path, 0)
    im = cv2.resize(im, (int(im.shape[1]*H/im.shape[0]), H))
    return im


def apply_cy(im, prof, poly_deg=2, strength=1.0, trim_outlier=True):
    """c(y) 多项式拟合 → 每行施加 dy=-c(y)*(1-u^2)，u 基于正文列。"""
    H, W = im.shape
    ys = np.array([p[0] for p in prof], float)
    cs = np.array([p[1] for p in prof], float)
    if trim_outlier:
        # 一次拟合后剔除残差大的（表格线/页码污染）
        p = np.polyfit(ys, cs, poly_deg)
        res = np.abs(np.polyval(p, ys) - cs)
        keep = res <= np.median(res)*3 + 1
        ys, cs = ys[keep], cs[keep]
    p = np.polyfit(ys, cs, poly_deg)
    cf = np.polyval(p, np.arange(H)) * strength
    x0 = int(np.median([q[2] for q in prof]))
    x1 = int(np.median([q[3] for q in prof]))
    u = (np.arange(W) - (x0+x1)/2) / max(1, (x1-x0)/2)
    shape = np.clip(1-u*u, 0, 1)
    mapX = np.tile(np.arange(W, dtype=np.float32), (H, 1))
    mapY = np.empty((H, W), np.float32)
    maxshift = max(2.0, H*0.02)
    for x in range(W):
        dy = np.clip(-cf*shape[x], -maxshift, maxshift)
        mapY[:, x] = np.clip(np.arange(H)+dy, 0, H-1).astype(np.float32)
    out = cv2.remap(im, mapX, mapY, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    return out, p, max(abs(cf))


def eval_curv(im):
    ink = ink_mask(im)
    bands = split_long_bands(ink, valley_rel=0.45)
    rng = text_range(ink, bands)
    return curv_metric(im, bands, rng)


if __name__ == '__main__':
    im = load_work(SRC)
    u0, l0, nu0, nl0, prof0 = eval_curv(im)
    print(f'原始 上={u0:.5f} 下={l0:.5f} n={nu0}/{nl0}')
    ys = [p[0] for p in prof0]; cs = [p[1] for p in prof0]
    print('c(y):', [(round(y), round(c,1)) for y,c in zip(ys,cs)])
    for deg in [2, 3]:
        for st in [0.5, 0.8, 1.0]:
            out, p, mx = apply_cy(im, prof0, poly_deg=deg, strength=st)
            cv2.imwrite(os.path.join(D, f'final_deg{deg}_st{st}.png'), out)
            u1, l1, nu1, nl1, _ = eval_curv(out)
            print(f'deg={deg} st={st} maxc={mx:.1f}: 上={u0:.5f}->{u1:.5f} '
                  f'下={l0:.5f}->{l1:.5f} 综合改善={(1-(u1+l1)/(u0+l0))*100:+.0f}%')
