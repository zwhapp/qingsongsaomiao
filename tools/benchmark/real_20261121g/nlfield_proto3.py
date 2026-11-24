#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""原型3：验证"下半页斜率单调变陡，y=0.718的-0.019是线框污染异常点"假设。

若剔除该异常点，下半页从 y=0.5 的 -0.014 单调降到 y=0.847 的 -0.095，
二次场应能表达。对比：含异常点 vs 剔除异常点 的二次场效果。
"""
import cv2, numpy as np, os
from nlfield_proto import glyph_slopes, report
D = os.path.dirname(os.path.abspath(__file__))


def apply_quad(gray, co, cap_ratio=0.06):
    h, w = gray.shape
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    r = yy / (h - 1.0)
    s = np.zeros((h, w), np.float32)
    for p in co:  # co 高次在前
        s = s * r + np.float32(p)
    dy = np.clip(s * (xx - w / 2.0), -h * cap_ratio, h * cap_ratio)
    mapy = np.clip(yy + dy, 0, h - 1).astype(np.float32)
    return cv2.remap(gray, xx, mapy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


def main():
    gray = cv2.imread(os.path.join(D, 'dump_p64_dwgray.png'), 0)
    h, w = gray.shape
    gl = glyph_slopes(gray)
    r = np.array([x[0] for x in gl]); s = np.array([x[1] for x in gl])
    good = np.abs(s) < 0.5
    r, s = r[good], s[good]

    print('原始点:', [(round(a, 3), round(b, 3)) for a, b in zip(r, s)])

    # 异常点检测：单点偏离局部(前后邻居均值)过大且符号与整体趋势相反
    # y=0.718 slope=-0.019，邻居 y=0.635:-0.060 / y=0.847:-0.095，明显偏高
    seq = sorted(zip(r, s))
    rs, ss = np.array([a for a, _ in seq]), np.array([b for _, b in seq])
    keep = np.ones(len(ss), bool)
    for i in range(1, len(ss) - 1):
        nb = (ss[i-1] + ss[i+1]) / 2
        if abs(ss[i] - nb) > 0.035:   # 孤立跳变
            keep[i] = False
            print(f'剔除异常: y={rs[i]:.3f} s={ss[i]:+.3f} (邻居均 {nb:+.3f})')
    rk, sk = rs[keep], ss[keep]

    for deg in [1, 2]:
        co_all = np.polyfit(r, s, deg)
        co_k = np.polyfit(rk, sk, deg)
        for tag, co in [('含异常', co_all), ('剔异常', co_k)]:
            out = apply_quad(gray, co)
            sl = glyph_slopes(out)
            low = [abs(v) for y, v in sl if y > 0.55]
            up = [abs(v) for y, v in sl if 0.15 < y < 0.5]
            print(f'deg={deg} {tag} co={np.round(co,4)} 上|s|={np.median(up):.4f} 下|s|={np.median(low):.4f}')
            if deg == 2 and tag == '剔异常':
                report('★剔异常二次场 applied', sl)
                cv2.imwrite(os.path.join(D, 'nl3_out_quad_clean.png'), out)
                # 肉眼对比 下半页：原始 | 剔异常二次场 | WPS
                wps = cv2.imread(os.path.join(D, 'wps_work.png'), 0)
                wps = cv2.resize(wps, (w, h), interpolation=cv2.INTER_AREA)
                ya, W = int(h * 0.55), 700
                def crop(x):
                    c = x[ya:, :]
                    return cv2.resize(c, (W, int(c.shape[0]*W/c.shape[1])), interpolation=cv2.INTER_CUBIC)
                panels = [crop(gray), crop(out), crop(wps)]
                Hs = max(p.shape[0] for p in panels)
                sep = np.full((Hs, 10), 200, np.uint8)
                def pad(x):
                    o = np.full((Hs, x.shape[1]), 255, np.uint8); o[:x.shape[0]] = x; return o
                panels = [pad(p) for p in panels]
                cmp = panels[0]
                for p in panels[1:]: cmp = np.hstack([cmp, sep, p])
                cv2.imwrite(os.path.join(D, 'nl3_compare_lower.png'), cmp)
                print('saved nl3_compare_lower.png')


if __name__ == '__main__':
    main()
