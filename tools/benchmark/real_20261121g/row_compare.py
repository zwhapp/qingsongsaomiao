#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""逐行对比当前输出与 WPS 的曲率/斜率，定位精度差距分布。"""
import cv2, numpy as np, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from proto_two_pass import ink_mask, split_long_bands, text_range
from proto_curve2 import measure_row_curv

D = os.path.dirname(os.path.abspath(__file__))


def profile(path, target_h=1200):
    im = cv2.imread(path, 0)
    im = cv2.resize(im, (int(im.shape[1]*target_h/im.shape[0]), target_h))
    ink = ink_mask(im)
    bands = split_long_bands(ink, valley_rel=0.45)
    rng = text_range(ink, bands)
    prof = measure_row_curv(im, bands, rng)
    return im, prof


if __name__ == '__main__':
    for name, path in [('当前输出', os.path.join(D,'dump_p64_out.png')),
                       ('用户app', os.path.join(D,'app.jpg')),
                       ('WPS', os.path.join(D,'wps.jpg'))]:
        im, prof = profile(path)
        H = im.shape[0]
        print(f'\n=== {name}  h={H} 行数={len(prof)} ===')
        for p in prof:
            rel = '上' if p[0] < H*0.5 else '下'
            print(f'  {rel} y={p[0]:6.1f} c={p[1]:+7.2f}px  c/w={p[1]/im.shape[1]:+.5f}')
