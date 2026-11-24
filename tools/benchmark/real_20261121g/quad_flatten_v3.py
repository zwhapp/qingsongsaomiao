#!/usr/bin/env py
# -*- coding: utf-8 -*-
"""二次场 v3：更高增益 + 重二值化，测试能否压平目标行且不糊字。"""
import cv2
import numpy as np
import os

D = os.path.dirname(os.path.abspath(__file__))
exec(open(os.path.join(D, 'quad_flatten_v2.py')).read().split('def main()')[0])


def main():
    bs = load_core()
    src = cv2.imread(os.path.join(D, 'lac6_rawangle_angtable_p2_out.png'), 0)
    ys, sags = measure_sag(src, bs)
    sm = smooth_series(ys, sags, 3)
    h, w = src.shape
    x0, x1 = int(w * .05), int(w * .78)
    cx, half = (x0 + x1) / 2.0, (x1 - x0) / 2.0
    xx, yy = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
    u = np.clip((xx - cx) / half, -1, 1)
    sg = np.interp(yy, ys, sm).astype(np.float32)
    for g in (1.2, 1.5, 1.8, 2.0, 2.5):
        out = cv2.remap(src, xx, yy - g * sg * (1 - u * u), cv2.INTER_LINEAR,
                        borderMode=cv2.BORDER_CONSTANT, borderValue=255)
        _, o2 = cv2.threshold(out, 127, 255, cv2.THRESH_BINARY)
        cv2.imwrite(os.path.join(D, 'qflat3_g%.1f.png' % g), o2)
        print('\n-- gain %.1f' % g)
        for y in (3222, 3354, 3488, 3622):
            s = bs(o2, y, half=60)
            print('  y%4d %s' % (y, '--' if not s else
                  'n%2d lin%5.2f quad%5.2f sag%+6.1f' %
                  (s['n'], s['lin'], s['quad'], s['sag'])))
        cv2.imwrite(os.path.join(D, 'qflat3_g%.1f_line.png' % g),
                    cv2.resize(o2[3180:3260, x0:x1], None, fx=2, fy=4,
                               interpolation=cv2.INTER_NEAREST))


if __name__ == '__main__':
    main()
