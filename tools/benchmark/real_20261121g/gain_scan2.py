#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""全增益扫描 + 逐行斜率明细，判断下半页残差是均匀欠矫还是局部异常。"""
import cv2, numpy as np, os
from nlfield_proto import glyph_slopes
D = os.path.dirname(os.path.abspath(__file__))
S0, S1 = 0.0754, -0.1789


def apply_linear(gray, s0, s1):
    h, w = gray.shape
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    r = yy / (h - 1.0)
    dy = np.clip((s0 + s1 * r) * (xx - w / 2.0), -h * 0.12, h * 0.12)
    mapy = np.clip(yy + dy, 0, h - 1).astype(np.float32)
    return cv2.remap(gray, xx, mapy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


def main():
    gray = cv2.imread(os.path.join(D, 'fp_current_dwgray.png'), 0)
    h, w = gray.shape
    raw = glyph_slopes(gray)
    print('RAW rows:')
    for r, s in raw:
        print('  r=%.3f s=%+.4f' % (r, s))
    for gain in [1.0, 1.2, 1.4, 1.6]:
        out = apply_linear(gray, S0*gain, S1*gain)
        sl = glyph_slopes(out)
        up = [v for r, v in sl if 0.15 < r < 0.45]
        dn = [v for r, v in sl if r > 0.62]
        mid = [v for r, v in sl if 0.45 <= r <= 0.62]
        print('gain=%.1f up=%+.4f(n=%d) mid=%+.4f(n=%d) dn=%+.4f(n=%d)' % (
            gain, np.median(up), len(up), np.median(mid), len(mid),
            np.median(dn), len(dn)))
        print('   lower rows:', ['%.3f:%+.4f' % (r, v) for r, v in sl if r > 0.62])


if __name__ == '__main__':
    main()
