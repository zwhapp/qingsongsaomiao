#!/usr/bin/env py
# -*- coding: utf-8 -*-
"""二次场 clamp 边界测试：消除 remap 顶部/底部黑边。"""
import cv2
import numpy as np
import os

D = os.path.dirname(os.path.abspath(__file__))
exec(open(os.path.join(D, 'bin_debug.py'), encoding='utf-8').read().split('if __name__')[0])


def load_core():
    ns = {'__file__': 'glyph_band_curv.py', '__name__': 'tmp'}
    exec(open(os.path.join(D, 'glyph_band_curv.py')).read().split('def scan(')[0], ns)
    return ns['band_stats']


def detect_bands(img):
    h, w = img.shape
    ink = (img[:, int(w * .05):int(w * .78)] < 150).astype(np.float32)
    row = ink.mean(axis=1)
    sm = cv2.GaussianBlur(row.reshape(-1, 1).astype(np.float32), (1, 15), 0).ravel()
    thr = max(sm.mean() * .35, .002)
    bands, inb, st = [], False, 0
    for y, v in enumerate(sm):
        if v > thr and not inb:
            st = y; inb = True
        elif v <= thr and inb:
            if y - st >= 10:
                bands.append((st, y))
            inb = False
    return bands


def measure_sag(img, bs, min_y=1400):
    ys, sags = [], []
    for a, b in detect_bands(img):
        cy = (a + b) // 2
        if cy < min_y:
            continue
        s = bs(img, cy, half=max(45, (b - a) // 2 + 10))
        if s and s['n'] >= 8 and -45 < s['sag'] < 10:
            ys.append(cy); sags.append(s['sag'])
    return np.array(ys, np.float32), np.array(sags, np.float32)


def main():
    bs = load_core()
    src = cv2.imread(os.path.join(D, 'lac6_rawangle_angtable_p2_preenh.png'), 0)
    h, w = src.shape
    x0, x1 = int(w * .05), int(w * .78)
    cx, half = (x0 + x1) / 2., (x1 - x0) / 2.
    ys, sags = measure_sag(src, bs)
    k = 3; pad = 1
    ext = np.r_[sags[:pad][::-1], sags, sags[-pad:][::-1]]
    sm = np.array([np.median(ext[i:i + k]) for i in range(len(sags))], np.float32)
    xx, yy = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
    u = np.clip((xx - cx) / half, -1, 1)
    sg = np.interp(yy, ys, sm).astype(np.float32)
    for g in (1.0, 1.3, 1.5):
        my = np.clip(yy - g * sg * (1 - u * u), 0, h - 1)
        warped = cv2.remap(src, xx, my, cv2.INTER_CUBIC,
                           borderMode=cv2.BORDER_REPLICATE)
        out = binarize_replica(warped)
        cv2.imwrite(os.path.join(D, 'qclamp_g%.1f.png' % g), out)
        print('\n=== clamp gain %.1f ===' % g)
        for y in (2416, 3222, 3488, 3622):
            s = bs(out, y, half=60)
            print('  y%4d %s' % (y, '--' if not s else
                  'n%2d lin%5.2f sag%+6.1f' % (s['n'], s['lin'], s['sag'])))
        cv2.imwrite(os.path.join(D, 'qclamp_g%.1f_line.png' % g),
                    cv2.resize(out[3180:3260, x0:x1], None, fx=2, fy=4,
                               interpolation=cv2.INTER_NEAREST))


if __name__ == '__main__':
    main()
