#!/usr/bin/env py
# -*- coding: utf-8 -*-
"""二次场跨样本验证：在多个 preenh 样本上跑 base vs g1.2，
用 rms_char 口径看目标行 sag/lin 变化 + 全页字形安全性指标（CC/黑占比）。

若某样本 sag 本来就很小（|sag|<3），场应几乎无作用（sag∝测量值）——
验证"自适应、不伤平地样本"。若表格页 sag 虚高导致大变形，则暴露口径污染。
"""
import cv2
import numpy as np
import os

D = os.path.dirname(os.path.abspath(__file__))
import quad_field_v4 as Q
from quad_field_v4 import detect_bands, measure_sag, median_smooth, binarize_full, load_rms_char


def safety(ink):
    """字形安全性：连通域数、黑占比、平均笔画宽。"""
    n, lab, st, ce = cv2.connectedComponentsWithStats((ink > 0).astype(np.uint8), 8)
    cc = n - 1
    inkpct = 100.0 * cv2.countNonZero(ink) / ink.size
    f = min(1.0, 800.0 / max(ink.shape))
    small = cv2.resize(ink, None, fx=f, fy=f, interpolation=cv2.INTER_AREA) if f < 1 else ink.copy()
    _, small = cv2.threshold(small, 127, 255, cv2.THRESH_BINARY)
    if cv2.countNonZero(small) == 0:
        sw = 10.0
    else:
        dist = cv2.distanceTransform(small, cv2.DIST_L2, 3)
        sw = float(dist[small > 0].mean() * 4.0)
    return cc, inkpct, sw


def sample_cy(shape):
    """目标行按页面比例估算（跨样本没有手工 cy，用 p2 的相对位置 3218/4020≈0.80）。"""
    return int(shape[0] * 0.80)


def main():
    rc = load_rms_char()
    samples = [
        ('lac6', 'lac6_rawangle_angtable_p2_preenh.png', 3218),
        ('up2',  'up2_up2_preenh.png',                    3213),
        ('v45d', 'v45d_p64_preenh.png',                   700),
        ('dump', 'dump_p64_preenh.png',                   700),
    ]
    print('%-6s %-7s %6s %6s %6s %6s %6s %6s' %
          ('sample', 'tag', 'lin', 'quad', 'sag', 'CC', 'ink%', 'strokeW'))
    for name, fn, cy_out in samples:
        src = cv2.imread(os.path.join(D, fn), 0)
        if src is None:
            print(name, 'MISSING')
            continue
        h, w = src.shape
        x0, x1 = int(w * .05), int(w * .78)
        cx, half = (x0 + x1) / 2., (x1 - x0) / 2.
        ys, sags = measure_sag(src, rc)
        if len(ys) < 5:
            print('%-6s sag points too few (%d)' % (name, len(ys)))
            continue
        sm = median_smooth(sags, 5)
        xx, yy = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
        u = np.clip((xx - cx) / half, -1, 1)
        sg = np.interp(yy, ys, sm).astype(np.float32)
        cy = int(cy_out * h / 4020) if 'p2' in name or name in ('lac6', 'up2') else cy_out
        for tag, g in [('base', 0.0), ('g1.2', 1.2)]:
            if g == 0:
                out = binarize_full(src)
            else:
                my = np.clip(yy - g * sg * (1 - u * u), 0, h - 1)
                warped = cv2.remap(src, xx, my, cv2.INTER_CUBIC,
                                   borderMode=cv2.BORDER_REPLICATE)
                out = binarize_full(warped)
            ink = 255 - out
            res = rc['measure'](out, cy)
            cc, ip, sw = safety(ink)
            if res:
                print('%-6s %-7s %6.2f %6.2f %+6.1f %6d %6.2f %6.2f' %
                      (name, tag, res['lin'], res['quad'], res['sag'], cc, ip, sw))
            else:
                print('%-6s %-7s   n/a                              %6d %6.2f %6.2f' %
                      (name, tag, cc, ip, sw))
            cv2.imwrite(os.path.join(D, 'xc_%s_%s.png' % (name, tag)), out)
        print()


if __name__ == '__main__':
    main()
