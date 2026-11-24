# -*- coding: utf-8 -*-
"""原型：基于行顶轮廓斜率/曲率的二维位移场（对标 WPS 平直度）。

场模型与 Kotlin LineField 一致：dy(x,y)=a(x)+b(x)*r(y)*rows。
a(x) 同时吸收全局斜率与二次弧线；b(x) 吸收随行号线性变化的斜率（梯形残留）。
"""
import os, sys
import cv2, numpy as np


def top_profiles(gray, min_ratio=0.003):
    if len(np.unique(gray)) > 16:
        _, bw = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    else:
        bw = np.where(gray < 128, 255, 0).astype(np.uint8)
    ink = (bw > 0)
    h, w = ink.shape
    proj = ink.sum(1)
    thr = max(3, int(w * min_ratio))
    on = proj > thr
    rows, y = [], 0
    while y < h:
        if on[y]:
            y0 = y
            while y < h and on[y]:
                y += 1
            if 8 <= y - y0 <= h * 0.10:
                rows.append((y0, y))
        else:
            y += 1
    feats = []
    for y0, y1 in rows:
        seg = ink[y0:y1]
        cols = np.where(seg.any(0))[0]
        if len(cols) < w * 0.3:
            continue
        x0, x1 = cols.min(), cols.max()
        if x1 - x0 < w * 0.25:
            continue
        tops = []; xs = []
        for x in range(x0, x1 + 1):
            ys = np.where(seg[:, x])[0]
            if len(ys):
                tops.append(ys[0]); xs.append(x)
        if len(xs) < 50:
            continue
        tops = np.array(tops, float); xs = np.array(xs, float)
        k = max(3, (len(tops) // 40) | 1); half = k // 2
        tops = np.array([np.median(tops[max(0, i-half):i+half+1]) for i in range(len(tops))])
        u = (xs - (x0 + x1) / 2.0) / ((x1 - x0) / 2.0)
        A = np.vstack([u*u, u, np.ones_like(u)]).T
        coef, *_ = np.linalg.lstsq(A, tops, rcond=None)
        slope = coef[1] / ((x1 - x0) / 2.0)  # dy/dx
        feats.append(dict(y0=y0, y1=y1, x0=x0, x1=x1, q=coef[0], slope=slope,
                          xc=(x0+x1)/2.0, span=(x1-x0)/2.0))
    return feats, w, h


def robust_line(y, v):
    """对角点鲁棒的加权最小二乘：先拟合，剔掉残差 > 2*MAD 的点再拟合。"""
    v = np.asarray(v, float); y = np.asarray(y, float)
    if len(v) < 3:
        return 0.0, 0.0
    A = np.vstack([y, np.ones_like(y)]).T
    c, *_ = np.linalg.lstsq(A, v, rcond=None)
    for _ in range(2):
        r = v - A @ c
        mad = np.median(np.abs(r - np.median(r))) * 1.4826 + 1e-6
        m = np.abs(r) <= 2.5 * mad
        if m.sum() < 3:
            break
        c, *_ = np.linalg.lstsq(A[m], v[m], rcond=None)
    return c[0], c[1]


def estimate_field(gray, strips=18, max_shift_ratio=0.04, slope_gain=1.0, curve_gain=1.0):
    feats, w, h = top_profiles(gray)
    if len(feats) < 4:
        return None, feats
    idx = np.arange(len(feats), dtype=float)
    slopes = np.array([f['slope'] for f in feats])
    s1, s0 = robust_line(idx, slopes)
    qs = np.array([f['q'] for f in feats])
    qmed = float(np.median(qs))
    # 列中心（按条带中心）
    edges = np.linspace(0, w, strips + 1).astype(int)
    xc = (edges[:-1] + edges[1:]) / 2.0
    xmid = w / 2.0
    u = (xc - xmid) / xmid
    # 注意 applyField 的 ty=y+a+b*ri，ri≈行序号；要抵消斜率需取负号
    a = slope_gain * s0 * (xc - xmid) + curve_gain * qmed * (u*u - np.mean(u*u))
    b = slope_gain * s1 * (xc - xmid)
    lim = max(2.0, h * max_shift_ratio)
    a = np.clip(a, -lim, lim)
    b = np.clip(b, -2*lim/max(1, len(feats)-1), 2*lim/max(1, len(feats)-1))
    # 3 点平滑
    k = np.array([0.25, 0.5, 0.25])
    a = np.convolve(np.pad(a, 1, mode='edge'), k, mode='valid')
    b = np.convolve(np.pad(b, 1, mode='edge'), k, mode='valid')
    AA = np.interp(np.arange(w), xc, a).astype(np.float32)
    BB = np.interp(np.arange(w), xc, b).astype(np.float32)
    field = AA[None, :] + BB[None, :] * (np.arange(h)[:, None] * (len(feats)-1) / max(1, h-1))
    return field.astype(np.float32), dict(s0=s0, s1=s1, q=qmed, n=len(feats), lim=lim, a=a, b=b)


def apply_field(gray, field):
    h, w = gray.shape[:2]
    xs, ys = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
    return cv2.remap(gray, xs, ys + field, cv2.INTER_LINEAR,
                     borderMode=cv2.BORDER_REPLICATE)


if __name__ == '__main__':
    sys.path.insert(0, os.path.dirname(__file__))
    from diag_curvature import curvature
    args = sys.argv[1:]
    sg = float(next((a.split('=')[1] for a in args if a.startswith('--sg=')), '1.0'))
    cg = float(next((a.split('=')[1] for a in args if a.startswith('--cg=')), '1.0'))
    files = [a for a in args if not a.startswith('--')]
    for p in files:
        g = cv2.imread(p, cv2.IMREAD_GRAYSCALE)
        f, info = estimate_field(g, slope_gain=sg, curve_gain=cg)
        print('===', os.path.basename(p), 'sg', sg, 'cg', cg,
              {k: (round(float(v), 3) if isinstance(v, (float, np.floating)) else v)
               for k, v in info.items() if k in ('s0', 's1', 'q', 'n', 'lim')})
        out = apply_field(g, f)
        tag = '%s_sg%.2f_cg%.2f.png' % (os.path.basename(p).split('.')[0], sg, cg)
        cv2.imwrite(os.path.join(os.path.dirname(p), '_' + tag), out)
        curvature(g, 'before ' + os.path.basename(p))
        curvature(out, 'after  ' + tag)
