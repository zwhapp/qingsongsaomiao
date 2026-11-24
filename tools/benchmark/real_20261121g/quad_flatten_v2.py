#!/usr/bin/env py
# -*- coding: utf-8 -*-
"""二次场展平 v2：修正归一化域——用文本跨度[x0,x1]作为 u 的 [-1,1] 域，
而不是整幅宽度。sag<0 表示文本跨度的中间比两端低 -sag 像素。
mapY = y - gain*sag(y)*(1-u^2), u=(x-cx)/halfSpan, clip 到 [-1,1]。
"""
import cv2
import numpy as np
import os

D = os.path.dirname(os.path.abspath(__file__))
exec(open(os.path.join(D, 'quad_flatten_proto.py')).read().split('if __name__')[0])


def main():
    bs = load_core()
    src = cv2.imread(os.path.join(D, 'lac6_rawangle_angtable_p2_out.png'), 0)
    ys, sags = measure_sag(src, bs)
    sm = smooth_series(ys, sags, 5)
    h, w = src.shape
    x0, x1 = int(w * .05), int(w * .78)
    cx, half = (x0 + x1) / 2.0, (x1 - x0) / 2.0
    xx, yy = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
    u = np.clip((xx - cx) / half, -1, 1)
    sag = np.interp(yy, ys, sm).astype(np.float32)
    report('before', src, bs)
    for g in (0.6, 0.8, 1.0, 1.2):
        my = yy - g * sag * (1.0 - u * u)
        out = cv2.remap(src, xx, my, cv2.INTER_LINEAR,
                        borderMode=cv2.BORDER_CONSTANT, borderValue=255)
        cv2.imwrite(os.path.join(D, 'qflat2_g%.1f.png' % g), out)
        report('after gain=%.1f' % g, out, bs)
        crop = out[3520:3690, x0:x1]
        cv2.imwrite(os.path.join(D, 'qflat2_g%.1f_line.png' % g),
                    cv2.resize(crop, None, fx=2, fy=4, interpolation=cv2.INTER_NEAREST))
    print('span x0=%d x1=%d cx=%.0f half=%.0f' % (x0, x1, cx, half))


if __name__ == '__main__':
    main()
