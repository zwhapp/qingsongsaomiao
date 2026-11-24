#!/usr/bin/env py
# -*- coding: utf-8 -*-
"""二次场在灰度阶段（preenh）施加，再走 app 同款二值化，避免二值图重采样糊字。
流程：preenh → 测 sag(y) → remap(INTER_CUBIC) → binarize(Python 复刻) → 测 rms。
"""
import cv2
import numpy as np
import os

D = os.path.dirname(os.path.abspath(__file__))
exec(open(os.path.join(D, 'quad_flatten_v2.py')).read().split('def main()')[0])


def binarize_replica(gray, kweak=0.08, rounds=2, ksize=3, shape=cv2.MORPH_ELLIPSE):
    """app Sauvola 双阈值二值化的 Python 复刻（与 bin_replica.py 一致）。"""
    g = gray.astype(np.float32)
    k = 31
    r = k // 2
    # 局部均值/标准差：积分图近似
    mean = cv2.blur(g, (k, k))
    mean2 = cv2.blur(g * g, (k, k))
    std = np.sqrt(np.maximum(mean2 - mean * mean, 0))
    tstrong = mean * (1 - 0.34) + mean * std * 0.34 / 128
    tweak = mean * (1 - kweak) + mean * std * kweak / 128
    strong = (g < tstrong).astype(np.uint8) * 255
    weak = (g < tweak).astype(np.uint8) * 255
    seed = strong.copy()
    grown = np.zeros_like(g, np.uint8)
    kern = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
    for _ in range(rounds):
        grown = cv2.dilate(seed, kern)
        grown = cv2.min(grown, weak)
        n = int(grown.sum() // 255)
        if n == 0:
            break
        seed = grown.copy()
    out = np.where(grown > 0, 0, 255).astype(np.uint8)
    return out


def main():
    bs = load_core()
    src = cv2.imread(os.path.join(D, 'lac6_rawangle_angtable_p2_preenh.png'), 0)
    h, w = src.shape
    x0, x1 = int(w * .05), int(w * .78)
    cx, half = (x0 + x1) / 2.0, (x1 - x0) / 2.0
    # 在灰度图上用同样口径测 sag（阈值 150 对灰度同样可用）
    ys, sags = measure_sag(src, bs)
    sm = smooth_series(ys, sags, 3)
    print('gray sag points', len(ys))
    for y, s, t in zip(ys, sags, sm):
        print(' y%4d raw%+6.1f smooth%+6.1f' % (y, s, t))
    base = binarize_replica(src)
    print('\n=== baseline binarize (no field) ===')
    for y in (2416, 3222, 3488, 3622):
        s = bs(base, y, half=60)
        print(' y%4d %s' % (y, '--' if not s else
              'n%2d lin%5.2f quad%5.2f sag%+6.1f' % (s['n'], s['lin'], s['quad'], s['sag'])))
    xx, yy = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
    u = np.clip((xx - cx) / half, -1, 1)
    sg = np.interp(yy, ys, sm).astype(np.float32)
    for g in (1.0, 1.5, 1.8, 2.0):
        warped = cv2.remap(src, xx, yy - g * sg * (1 - u * u), cv2.INTER_CUBIC,
                           borderMode=cv2.BORDER_CONSTANT, borderValue=255)
        out = binarize_replica(warped)
        cv2.imwrite(os.path.join(D, 'qgray_g%.1f.png' % g), out)
        print('\n=== gain %.1f ===' % g)
        for y in (2416, 3222, 3488, 3622):
            s = bs(out, y, half=60)
            print(' y%4d %s' % (y, '--' if not s else
                  'n%2d lin%5.2f quad%5.2f sag%+6.1f' % (s['n'], s['lin'], s['quad'], s['sag'])))
        cv2.imwrite(os.path.join(D, 'qgray_g%.1f_line.png' % g),
                    cv2.resize(out[3180:3260, x0:x1], None, fx=2, fy=4,
                               interpolation=cv2.INTER_NEAREST))


if __name__ == '__main__':
    main()
