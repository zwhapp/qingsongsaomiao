#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""干净验证：从 WPS 理想输出反向施加下半页局部二次弯曲，对比线性场/二次场的恢复能力。"""
import cv2, numpy as np, os, sys
from analyze2 import measure, stats
from proto_quadratic import estimate_quad, apply_field

D = os.path.dirname(os.path.abspath(__file__))
K = 17.6  # 使下半页底部曲率 ~0.011 (K/w = 0.011)


def bend(img, kmax, y0frac=0.5, power=2.0):
    h, w = img.shape
    mapY = np.empty((h, w), dtype=np.float32)
    u = (np.arange(w) - w/2.0) / (w/2.0)
    for y in range(h):
        r = max(0.0, (y/h - y0frac) / (1.0 - y0frac))
        dy = kmax * (r ** power) * u * u
        mapY[y, :] = np.clip(y + dy, 0, h-1)
    mapX = np.tile(np.arange(w, dtype=np.float32), (h, 1))
    return cv2.remap(img, mapX, mapY, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


def curvature_median(rows, h, frac_lo=0.5):
    sel = [r for r in rows if r[0] > frac_lo*h]
    if not sel:
        return float('nan'), float('nan')
    return (np.median([r[2] for r in sel]),
            np.median(np.abs([r[2] for r in sel])))


if __name__ == '__main__':
    wps = cv2.imread(os.path.join(D, 'wps.jpg'), cv2.IMREAD_GRAYSCALE)
    h, w = wps.shape
    bent = bend(wps, K)
    cv2.imwrite(os.path.join(D, 'synth_bent.png'), bent)

    _, r0 = measure(os.path.join(D, 'wps.jpg'))
    _, r1 = measure(os.path.join(D, 'synth_bent.png'))
    c0 = curvature_median(r0, h)
    c1 = curvature_median(r1, h)
    print(f"WPS 真值下半页曲率 中位={c0[0]:+.5f} |中位|={c0[1]:.5f}")
    print(f"施加弯曲后下半页曲率 中位={c1[0]:+.5f} |中位|={c1[1]:.5f}")
    print(f"目标 App 实测 |曲率|中位=0.01107")

    for quad in (False, True):
        f = estimate_quad(bent, use_quad=quad)
        if f is None:
            print(f"{'二次' if quad else '线性'}: 估计失败")
            continue
        out, mx, pad = apply_field(bent, f)
        tag = 'q' if quad else 'l'
        p = os.path.join(D, f'synth_fix_{tag}.png')
        cv2.imwrite(p, out)
        _, r2 = measure(p)
        c2 = curvature_median(r2, h)
        name = '二次场' if quad else '线性场'
        print(f"{name}: maxShift={mx:.2f} |a|={np.median(np.abs(f['a'])):.3f} "
              f"|b|={np.median(np.abs(f['b'])):.3f} |c|={np.median(np.abs(f['c'])):.5f} "
              f"→ 下半页曲率中位={c2[0]:+.5f} |中位|={c2[1]:.5f}")
