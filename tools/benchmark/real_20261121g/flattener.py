#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""独立原型：完整逐行拉直（斜率 + 碗状），在真实图上肉眼验证。

与旧第三程的区别：
- 旧：只测每行的"碗状系数 c"，再用三次多项式跨行平滑 -> 丢失每行斜率，
      且下半页行检测盲区导致 c(y) 外推错误。
- 新：逐行测顶轮廓 top[x]，拟合 top = p0 + p1*xn + p2*xn^2（xn 归一化），
      p1=斜率项、p2=碗状项；沿 y 平滑后生成 dy(x,y)=-(p1*xn+p2*xn^2)，
      同时校正倾斜和碗状，不限定对称。

用法: python flattener.py <input> <output>
"""
import cv2
import numpy as np
import os
import sys

D = os.path.dirname(os.path.abspath(__file__))
H = 1400
X0, X1 = 0.08, 0.92
MED = 21          # 顶轮廓中值滤波窗口（约字符宽度）


def load(path):
    im = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    if im is None:
        raise IOError(path)
    return cv2.resize(im, (int(im.shape[1] * H / im.shape[0]), H),
                      interpolation=cv2.INTER_AREA), im.shape[1], im.shape[0]


def detect_bands(ink):
    h, w = ink.shape
    x0, x1 = int(X0 * w), int(X1 * w)
    proj = ink[:, x0:x1].sum(axis=1).astype(float)
    proj = np.convolve(proj, np.ones(3) / 3, mode='same')
    thr = max(3.0, proj.max() * 0.10)
    on = proj > thr
    segs = []
    i = 0
    while i < h:
        if not on[i]:
            i += 1
            continue
        a = i
        while i < h and on[i]:
            i += 1
        segs.append([a, i])
    merged = []
    for a, b in segs:
        if merged and a - merged[-1][1] < 4:
            merged[-1][1] = b
        else:
            merged.append([a, b])
    out = []
    for a, b in merged:
        ht = b - a
        if 8 <= ht <= 165:
            out.append((a, b))
    return out


def row_top(ink, a, b):
    """行带内逐列顶轮廓（含上下文余量），中值平滑。返回 (xs, top) 或 None。"""
    h, w = ink.shape
    y0 = max(0, a - 4); y1 = min(h, b + 4)
    sub = ink[y0:y1, :]
    colmax = sub.sum(axis=0)
    top = np.full(w, np.nan)
    for x in range(w):
        idx = np.where(sub[:, x] > 0)[0]
        if len(idx):
            top[x] = y0 + idx[0]
    valid = ~np.isnan(top)
    x0, x1 = int(X0 * w), int(X1 * w)
    valid[:x0] = False; valid[x1:] = False
    if valid.sum() < 0.5 * (x1 - x0):
        return None, None
    # 中值平滑（只在不连续段内）
    xs = np.arange(w)
    topf = np.copy(top)
    good = valid
    # 简单中值：用滑动窗口，忽略 nan
    k = MED // 2
    sm = np.copy(topf)
    for x in range(x0, x1):
        lo = max(x0, x - k); hi = min(x1, x + k + 1)
        vals = topf[lo:hi]
        vals = vals[~np.isnan(vals)]
        if len(vals):
            sm[x] = np.median(vals)
    return xs[valid], sm[valid]


def smooth_curve(y, k=7):
    if len(y) < k:
        return y
    return np.convolve(y, np.ones(k) / k, mode='same')


def build_field(im):
    ink = (im < 150).astype(np.uint8)
    h, w = ink.shape
    bands = detect_bands(ink)
    print('bands detected:', len(bands))
    rows = []
    for a, b in bands:
        xs, top = row_top(ink, a, b)
        if xs is None or len(xs) < 60:
            continue
        mid = (X0 + X1) / 2 * w
        half = (X1 - X0) / 2 * w
        xn = (xs - mid) / half
        # 拟合 top = p0 + p1*xn + p2*xn^2 （全域，权重均匀）
        A = np.vstack([np.ones_like(xn), xn, xn * xn]).T
        co, *_ = np.linalg.lstsq(A, top, rcond=None)
        center = (a + b) / 2.0
        rows.append((center, co[1], co[2]))  # y, 斜率p1, 碗状p2
    if len(rows) < 4:
        return None, bands, rows
    rows = np.array(sorted(rows))
    ys = rows[:, 0]
    p1 = smooth_curve(rows[:, 1])
    p2 = smooth_curve(rows[:, 2])
    # 生成 dy(x,y)
    mid = (X0 + X1) / 2 * w
    half = (X1 - X0) / 2 * w
    xx = np.arange(w, dtype=float)
    xn = (xx - mid) / half
    dy = np.zeros((h, w), dtype=np.float32)
    max_shift = h * 0.02
    for y in range(h):
        # 沿 y 插值 p1,p2（行外 clamp）
        a1 = np.interp(y, ys, p1)
        a2 = np.interp(y, ys, p2)
        shift = -(a1 * xn + a2 * xn * xn)   # 负号=反向校正
        shift = np.clip(shift, -max_shift, max_shift)
        dy[y, :] = shift
    return dy, bands, rows


def apply(im, dy):
    h, w = im.shape
    mapx = np.tile(np.arange(w, dtype=np.float32), (h, 1))
    mapy = np.arange(h, dtype=np.float32)[:, None] + dy
    mapy = np.clip(mapy, 0, h - 1).astype(np.float32)
    return cv2.remap(im, mapx, mapy, cv2.INTER_LINEAR,
                     borderMode=cv2.BORDER_REPLICATE)


def main():
    src = sys.argv[1] if len(sys.argv) > 1 else 'user_new_v79.jpg'
    dst = sys.argv[2] if len(sys.argv) > 2 else 'flat_out.png'
    small, ow, oh = load(os.path.join(D, src))
    dy, bands, rows = build_field(small)
    if dy is None:
        print('FAIL: too few rows'); return
    flat = apply(small, dy)
    # 恢复到原始尺寸
    flat = cv2.resize(flat, (ow, oh), interpolation=cv2.INTER_CUBIC)
    cv2.imwrite(os.path.join(D, dst), flat)
    # before/after 下半页并排
    y0, y1 = int(oh * 0.52), int(oh * 0.96)
    a = cv2.imread(os.path.join(D, src), 0)[y0:y1, :]
    b = flat[y0:y1, :]
    W = 760
    def rs(x): return cv2.resize(x, (W, int(x.shape[0] * W / x.shape[1])), interpolation=cv2.INTER_AREA)
    a, b = rs(a), rs(b)
    Hh = max(a.shape[0], b.shape[0])
    def pad(x):
        o = np.full((Hh, x.shape[1]), 255, np.uint8); o[:x.shape[0]] = x; return o
    sep = np.full((Hh, 12), 128, np.uint8)
    cv2.imwrite(os.path.join(D, 'flat_compare_bottom.png'), np.hstack([pad(a), sep, pad(b)]))
    print('rows (y,p1斜率,p2碗状):')
    for r in rows:
        print('  y=%.0f  p1=%+7.2f  p2=%+7.2f' % (r[0], r[1], r[2]))
    print('saved', dst)


if __name__ == '__main__':
    main()
