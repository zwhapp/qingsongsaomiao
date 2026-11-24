#!/usr/bin/env py
# -*- coding: utf-8 -*-
"""把目标行每个字顶连通域按拟合残差着色画框，判定离群来源：
   完整大字但位置偏 → 几何行内起伏；碎块/扁平域 → 二值化破碎。
"""
import cv2
import numpy as np
import os

D = os.path.dirname(os.path.abspath(__file__))
CASES = [('NEW', 'lac6_rawangle_angtable_p2_out.png', 3218),
         ('WPS', 'wps_pair_wps.jpg', 1610)]


def run(tag, fn, cy):
    im = cv2.imread(os.path.join(D, fn), 0)
    h, w = im.shape
    y0, y1 = cy - 50, cy + 50
    x0, x1 = int(w * 0.05), int(w * 0.78)
    roi = im[y0:y1, x0:x1]
    bw = cv2.threshold(roi, 150, 255, cv2.THRESH_BINARY_INV)[1]
    n, lab, st, ce = cv2.connectedComponentsWithStats(bw)
    pts = []
    for i in range(1, n):
        x, y, ww, hh, area = st[i]
        if area < 25 or hh <= 0:
            continue
        if not (0.35 <= ww / hh <= 3.2):
            continue
        if not (15 <= hh <= 80):
            continue
        pts.append(dict(i=i, x=x, y=y, ww=ww, hh=hh, area=area,
                        cx=x + ww / 2, top=y + 0.06 * hh + y0))
    pts.sort(key=lambda p: p['cx'])
    xs = np.array([p['cx'] for p in pts]); ys = np.array([p['top'] for p in pts])
    lo = xs.min() + 0.05 * (xs.max() - xs.min())
    hi = xs.max() - 0.05 * (xs.max() - xs.min())
    keep = [(p) for p in pts if lo <= p['cx'] <= hi]
    kx = np.array([p['cx'] for p in keep]); ky = np.array([p['top'] for p in keep])
    A = np.vstack([kx, np.ones_like(kx)]).T
    c = np.linalg.lstsq(A, ky, rcond=None)[0]
    for p in pts:
        p['resid'] = p['top'] - (c[0] * p['cx'] + c[1])
    ang = np.degrees(np.arctan(c[0]))
    rms = float(np.sqrt(np.mean([p['resid'] ** 2 for p in keep])))

    v = cv2.cvtColor(im[y0:y1, x0:x1], cv2.COLOR_GRAY2BGR)
    for p in pts:
        rr = p['resid']
        if abs(rr) > 18:
            col = (0, 0, 255)      # 大离群 红
        elif abs(rr) > 10:
            col = (0, 140, 255)    # 中 橙
        else:
            col = (0, 200, 0)      # 正常 绿
        cv2.rectangle(v, (p['x'], p['y']), (p['x'] + p['ww'], p['y'] + p['hh']), col, 2)
        cv2.putText(v, '%+.0f' % rr, (p['x'], max(10, p['y'] - 2)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, col, 1)
    p0 = (int(kx.min()), int(c[0] * kx.min() + c[1] - y0))
    p1 = (int(kx.max()), int(c[0] * kx.max() + c[1] - y0))
    cv2.line(v, p0, p1, (255, 0, 255), 2)
    cv2.putText(v, '%s ang=%+.2f rms=%.1f' % (tag, ang, rms), (10, 18),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 0, 255), 2)
    out = os.path.join(D, 'rms_boxes_%s.png' % tag)
    # 缩放到可看宽度
    sc = min(1.0, 1800 / v.shape[1])
    vv = cv2.resize(v, None, fx=sc, fy=sc * 2, interpolation=cv2.INTER_CUBIC)
    cv2.imwrite(out, vv)
    print('\n=== %s ang=%+.2f rms=%.1f n=%d ===' % (tag, ang, rms, len(keep)))
    for p in sorted(pts, key=lambda q: -abs(q['resid']))[:10]:
        print('  x=%4d top=%.0f resid=%+6.1f  box=%dx%d area=%d %s' %
              (p['cx'], p['top'], p['resid'], p['ww'], p['hh'], p['area'],
               'FRAGMENT' if p['hh'] < 30 else ''))
    print('wrote', out)


for t in CASES:
    run(*t)
