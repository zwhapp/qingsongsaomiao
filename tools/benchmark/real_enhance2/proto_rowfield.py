# -*- coding: utf-8 -*-
"""原型：逐行斜率/曲率场（更强展平模型）。

dy(x,y)=slope(y)*(x-xmid)+q(y)*(u^2-mean_u2)，slope/q 由每行顶端轮廓二次拟合得到。
与当前 LineField 的 a(x)+b(x)*r 相比，允许斜率随 y 非线性变化（梯形/卷曲残留）。
"""
import os, sys
import cv2, numpy as np
from proto_linefield2 import top_profiles, apply_field, robust_line


def smooth3(v):
    v = np.asarray(v, float)
    return np.convolve(np.pad(v, 1, mode='edge'), [0.25, 0.5, 0.25], mode='valid')


def estimate_row_field(gray, max_shift_ratio=0.04, slope_gain=1.0, curve_gain=0.6, mode='winsor'):
    feats, w, h = top_profiles(gray)
    if len(feats) < 4:
        return None, None
    slopes = np.array([f['slope'] for f in feats], float)
    qs = np.array([f['q'] for f in feats], float)
    if mode == 'winsor':
        def winsor(v):
            med = np.median(v); mad = np.median(np.abs(v - med)) * 1.4826 + 1e-6
            return np.clip(v, med - 2.5*mad, med + 2.5*mad)
        slopes = winsor(slopes); qs = winsor(qs)
    slopes = smooth3(slopes) * slope_gain
    qs = smooth3(qs) * curve_gain
    lim = max(2.0, h * max_shift_ratio)
    # 逐行 y 中心 → 行序号坐标
    yc = np.array([(f['y0'] + f['y1']) / 2.0 for f in feats], float)
    grid = np.arange(h, dtype=float)
    sy = np.interp(grid, yc, slopes)
    sq = np.interp(grid, yc, qs)
    x = np.arange(w, dtype=np.float32)
    xmid = w / 2.0
    u = (x - xmid) / xmid
    const = float(np.mean(u*u))
    # shift = source deviation（apply: out(y)=src(y+shift)，特征上移）
    field = sy[:, None] * (x[None, :] - xmid) + sq[:, None] * (u[None, :]**2 - const)
    field = np.clip(field, -lim, lim).astype(np.float32)
    return field, dict(slopes=slopes, qs=qs, n=len(feats), lim=lim)


if __name__ == '__main__':
    sys.path.insert(0, os.path.dirname(__file__))
    from diag_curvature import curvature
    args = sys.argv[1:]
    sg = float(next((a.split('=')[1] for a in args if a.startswith('--sg=')), '1.0'))
    cg = float(next((a.split('=')[1] for a in args if a.startswith('--cg=')), '0.6'))
    md = next((a.split('=')[1] for a in args if a.startswith('--mode=')), 'winsor')
    files = [a for a in args if not a.startswith('--')]
    for p in files:
        g = cv2.imread(p, cv2.IMREAD_GRAYSCALE)
        f, info = estimate_row_field(g, slope_gain=sg, curve_gain=cg, mode=md)
        if f is None:
            print(p, 'NO FIELD'); continue
        print('===', os.path.basename(p), 'sg', sg, 'cg', cg, 'mode', md, 'n', info['n'])
        out = apply_field(g, f)
        tag = '%s_r_sg%.2f_cg%.2f_%s.png' % (os.path.basename(p).split('.')[0], sg, cg, md)
        cv2.imwrite(os.path.join(os.path.dirname(p), '_' + tag), out)
        curvature(g, 'before ' + os.path.basename(p))
        curvature(out, 'after  ' + tag)
