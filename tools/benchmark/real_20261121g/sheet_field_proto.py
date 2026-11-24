#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""cubic-sheet 二次场原型：dy = q·(r-r0)·((x-w/2)/(w/2))²·(w/2)·k

更直接的形式：目标是让拟合出的 c2(r) 归零。
施加 dy = Q(r)·xn²  (xn=(x-w/2)/(w/2), Q 单位 px)，则
字中心 y' = y + Q(r)·xn²，拟合 c2' = c2 + Q(r)。
故取 Q(r) = -c2_fit(r) = -(a + b·r)。

但完全归零可能过强；扫描 gain∈[0,1.2] 看弧度与斜率的平衡。
同时叠加已有的线性剪切场 s0/s1，验证两场不打架。
"""
import cv2
import numpy as np
from glyph_curv_diag import glyph_curv

A, B = 39.343, -98.640   # c2(r) = A + B*r
S0, S1 = 0.0754*1.5, -0.1789*1.5  # 当前线性场 gain1.5


def apply_sheet(gray, q_gain=1.0, lin_gain=1.0, r0=0.4, a=A, b=B):
    h, w = gray.shape
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    r = yy / (h - 1.0)
    xn = (xx - w / 2.0) / (w / 2.0)
    # 二次场：Q(r) = -(a+b*r)，减去 r0 处偏置避免整页统一抬升（保斜率）
    Q = -q_gain * (a + b * (r - r0))
    dy = Q * xn * xn + (S0 * lin_gain + S1 * lin_gain * r) * (xx - w / 2.0)
    dy = np.clip(dy, -h * 0.15, h * 0.15)
    mapy = np.clip(yy + dy, 0, h - 1).astype(np.float32)
    return cv2.remap(gray, xx, mapy, cv2.INTER_LINEAR,
                     borderMode=cv2.BORDER_REPLICATE)


def summarize(gray):
    sl = glyph_curv(gray)
    up_c2 = [d['c2'] for d in sl if d['r'] < 0.5]
    dn_c2 = [d['c2'] for d in sl if d['r'] > 0.6]
    up_sl = [d['slope'] for d in sl if d['r'] < 0.5]
    dn_sl = [d['slope'] for d in sl if d['r'] > 0.6]
    m = lambda v: np.median(v) if v else float('nan')
    return m(up_c2), m(dn_c2), m(up_sl), m(dn_sl), len(sl)


def main():
    raw = cv2.imread('dump_p64_dwgray.png', 0)
    wps = cv2.resize(cv2.imread('wps_work.png', 0),
                     (raw.shape[1], raw.shape[0]), interpolation=cv2.INTER_AREA)
    print('%-22s %8s %8s %8s %8s' % ('case', 'up_c2', 'dn_c2', 'up_sl', 'dn_sl'))
    for name, g in [('RAW', raw), ('WPS', wps)]:
        u, d, us, ds, n = summarize(g)
        print('%-22s %+8.2f %+8.2f %+8.4f %+8.4f' % (name, u, d, us, ds))
    for qg in [0.0, 0.3, 0.5, 0.7, 0.9, 1.0, 1.2]:
        out = apply_sheet(raw, q_gain=qg, lin_gain=1.0)
        u, d, us, ds, n = summarize(out)
        print('q=%.1f lin=1.0        %+8.2f %+8.2f %+8.4f %+8.4f' % (qg, u, d, us, ds))


if __name__ == '__main__':
    main()
