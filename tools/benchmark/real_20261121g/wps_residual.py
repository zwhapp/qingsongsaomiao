#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""对照实验：app 输出(gain=1.0) / gain 扫描后的模拟输出 / WPS 参考，
用同一单字斜率口径与 Hough 口径测量残余，判断 WPS 是否真的完全无扭转。"""
import cv2, numpy as np, os
from nlfield_proto import glyph_slopes
D = os.path.dirname(os.path.abspath(__file__))

S0, S1 = 0.0754, -0.1789


def apply_linear(gray, s0, s1):
    h, w = gray.shape
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    r = yy / (h - 1.0)
    dy = np.clip((s0 + s1 * r) * (xx - w / 2.0), -h * 0.10, h * 0.10)
    mapy = np.clip(yy + dy, 0, h - 1).astype(np.float32)
    return cv2.remap(gray, xx, mapy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


def report(tag, arr):
    up = [v for y, v in arr if 0.15 < y < 0.45]
    dn = [v for y, v in arr if y > 0.62]
    print('%-28s up-med=%+.4f(n=%d) dn-med=%+.4f(n=%d)' % (
        tag, np.median(up), len(up), np.median(dn), len(dn)))


def main():
    gray = cv2.imread(os.path.join(D, 'fp_current_dwgray.png'), 0)
    h, w = gray.shape
    # WPS 参考对齐到 dwgray 尺寸
    wps = cv2.imread(os.path.join(D, 'wps_work.png'), 0)
    if wps is None:
        wps = cv2.imread(os.path.join(D, 'wps.jpg'), 0)
    wps = cv2.resize(wps, (w, h), interpolation=cv2.INTER_AREA)

    report('raw dwgray', glyph_slopes(gray))
    report('app out (gain=1.0)', glyph_slopes(apply_linear(gray, S0, S1)))
    for g in [1.2, 1.4]:
        report('sim gain=%.1f' % g, glyph_slopes(apply_linear(gray, S0*g, S1*g)))
    report('WPS reference', glyph_slopes(wps))

    # 下半页肉眼对比图：app out | gain1.4 | WPS
    ga = apply_linear(gray, S0*1.0, S1*1.0)
    gb = apply_linear(gray, S0*1.4, S1*1.4)
    ya, W = int(h*0.62), 700
    def crop(x):
        c = x[ya:, :]
        return cv2.resize(c, (W, int(c.shape[0]*W/c.shape[1])), interpolation=cv2.INTER_CUBIC)
    panels = [crop(ga), crop(gb), crop(wps)]
    for i, p in enumerate(panels):
        cv2.putText(p, ['g1.0', 'g1.4', 'WPS'][i], (6, 26),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 2)
    Hs = max(p.shape[0] for p in panels)
    sep = np.full((Hs, 10), 200, np.uint8)
    def pad(x):
        o = np.full((Hs, x.shape[1]), 255, np.uint8); o[:x.shape[0]] = x; return o
    cmpimg = pad(panels[0])
    for p in panels[1:]:
        cmpimg = np.hstack([cmpimg, sep, pad(p)])
    cv2.imwrite(os.path.join(D, 'gain_vs_wps_lower.png'), cmpimg)
    print('saved gain_vs_wps_lower.png')


if __name__ == '__main__':
    main()
