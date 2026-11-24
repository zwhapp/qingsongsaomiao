#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""P2 二次全页场：施加后【重新测量】+ 肉眼 A/B（离线，不碰 app）。

铁律：拟合残差改善 ≠ 输出改善（口径污染）。必须在施加场后用同一可信口径
重测斜率离散，并输出肉眼 A/B 裁图。

对比三种场（均为低维整体参数化，拟合域=采样域 r=y/(h-1)）：
  - none     : 不施加
  - linear   : s0+s1*r         (当前 estimateFullPageTwist 的场形式)
  - quad     : s0+s1*r+s2*r^2  (P2 候选)
场施加: dy(x,y)=s(r)*(x-w/2), mapy=yy+dy, remap  (与 applyLineTwist 同号同域)

关键防护：
  1. 上半页(r<0.55,纯正文) 与 下半页(r>0.58,表格区) 分开统计；
  2. 若 q uad 的增益靠下半页表格误检点撑起来，上半页重测不会改善 → 暴露；
  3. 输出最大位移 px，检查字形剪切风险。
"""
import cv2
import numpy as np
import os

HERE = os.path.dirname(os.path.abspath(__file__))
from p2_quad_diag import glyph_slopes, robust_fit


def apply_field(gray, coef, gain=1.0, clip_ratio=0.06):
    h, w = gray.shape
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    r = yy / (h - 1.0)
    s = np.polyval(np.asarray(coef) * gain, r)
    dy = s * (xx - w / 2.0)
    lim = clip_ratio * h
    peak = float(np.max(np.abs(dy)))
    if peak > lim:
        dy = dy * (lim / peak)
    mapy = (yy + dy).astype(np.float32)
    return cv2.remap(gray, xx, mapy, cv2.INTER_LINEAR,
                     borderMode=cv2.BORDER_REPLICATE), peak, min(peak, lim)


def slope_stats(gray):
    pts = glyph_slopes(gray)
    if len(pts) < 6:
        return None, pts
    r = np.array([p[0] for p in pts]); s = np.array([p[1] for p in pts])
    def seg(mask):
        ss = s[mask]
        if len(ss) < 3:
            return (float('nan'), float('nan'), 0)
        med = float(np.median(ss))
        mad = float(np.median(np.abs(ss - med)) * 1.4826)
        return med, mad, len(ss)
    up = seg(r < 0.55)
    dn = seg(r > 0.58)
    all_ = seg(np.ones_like(r, dtype=bool))
    return dict(up=up, dn=dn, all=all_, n=len(pts)), pts


def fmt(seg):
    return "med=%+.4f mad=%.4f n=%d" % seg if seg[2] else "n=%d" % seg[2]


def ab_montage(crops, labels, out):
    """竖向拼接：每幅缩放到统一宽度。"""
    W = 700
    parts = []
    for c, lab in zip(crops, labels):
        sc = W / c.shape[1]
        rs = cv2.resize(c, (W, int(c.shape[0] * sc)), interpolation=cv2.INTER_AREA)
        cv2.putText(rs, lab, (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
        parts.append(rs)
    H = max(p.shape[0] for p in parts)
    parts = [np.pad(p, ((0, H - p.shape[0]), (0, 0), (0, 0)),
                    constant_values=255) if p.ndim == 3 else
             np.pad(p, ((0, H - p.shape[0]), (0, 0)), constant_values=255)
             for p in parts]
    cv2.imwrite(out, np.vstack(parts))


def analyze(path, tag):
    gray = cv2.imread(path, 0)
    if gray is None:
        print("[skip]", path); return
    pts = glyph_slopes(gray)
    if len(pts) < 6:
        print("[%s] too few rows" % tag); return
    r = np.array([p[0] for p in pts]); s = np.array([p[1] for p in pts])
    c_lin, _ = robust_fit(r, s, 1)
    c_quad, _ = robust_fit(r, s, 2)

    print("\n===== %s (%dx%d, glyph rows=%d) =====" % (tag, gray.shape[1], gray.shape[0], len(pts)))
    print("  lin coef=%s  quad coef=%s" % (np.round(c_lin, 4), np.round(c_quad, 4)))

    variants = [
        ("none  ", None, 1.0),
        ("lin1.0", c_lin, 1.0),
        ("lin1.5", c_lin, 1.5),
        ("quad1.0", c_quad, 1.0),
        ("quad1.3", c_quad, 1.3),
    ]
    images = {}
    for name, coef, gain in variants:
        if coef is None:
            out = gray.copy(); peak = reported = 0.0
        else:
            out, peak, reported = apply_field(gray, coef, gain)
        st, _ = slope_stats(out)
        images[name.strip()] = out
        if st is None:
            print("  %-8s -> too few rows after warp" % name); continue
        print("  %-8s | peak=%5.1f clipped=%5.1f | UP %s | DN %s"
              % (name, peak, reported, fmt(st['up']), fmt(st['dn'])))

    # 肉眼 A/B：下半页放大（60%~100% 高度）
    h = gray.shape[0]
    y0 = int(h * 0.55)
    order = ["none", "lin1.5", "quad1.0", "quad1.3"]
    crops = [images[k][y0:, :] for k in order]
    labs = ["RAW (no field)", "LINEAR gain1.5 (current)",
            "QUAD gain1.0", "QUAD gain1.3"]
    out = os.path.join(HERE, "p2quad_apply_%s.png" % tag.replace('-', '_'))
    ab_montage(crops, labs, out)
    print("  wrote", out)


def main():
    analyze(os.path.join(HERE, "dump_p64_dwgray.png"), "p64-keystone")
    analyze(os.path.join(HERE, "up2_up2_dwgray.png"), "p2-bent")


if __name__ == '__main__':
    main()
