#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""逐字模拟 Kotlin 新逻辑（下半页欠矫增益），验证 p64 结果与 WPS 对齐。

Kotlin 侧改动：三重闸门后，若 |medLower| >= FPG_MIN_UNDERFIX(0.015)，
gain = clamp(|medLower|/FPG_TARGET_SLOPE(0.008), 1, FPG_MAX_GAIN(2.0))；
只加深 s1（不改变 r=0 处截距）：extra=(gain-1)*|medLower|/mean(r_lower)，
方向须与 s1 一致才加。然后照旧限幅 FPG_MAX_SHIFT_RATIO。
"""
import cv2, numpy as np, os
from nlfield_proto import glyph_slopes
D = os.path.dirname(os.path.abspath(__file__))

FPG_MIN_RGAP = 0.30
FPG_MIN_GRAD = 0.15
FPG_MIN_HALF_SLOPE = 0.008
FPG_MAX_SHIFT_RATIO = 0.06
FPG_MIN_UNDERFIX = 0.015
FPG_TARGET_SLOPE = 0.008
FPG_MAX_GAIN = 2.0


def median(x):
    return float(np.median(np.array(x)))


def estimate_full_page_twist(gl, proj_rmax, h, w, new_logic=True):
    """gl: list of (r, slope); 复刻 Kotlin 闸门+拟合+（新）增益+限幅。"""
    if len(gl) < 8: return None
    glyph_rmax = max(r for r, s in gl)
    if glyph_rmax - proj_rmax < FPG_MIN_RGAP: return None
    good = [(r, s) for r, s in gl if abs(s) < 0.5]
    if len(good) < 8: return None
    rs = np.array([r for r, s in good]); ss = np.array([s for r, s in good])
    s1, s0 = np.polyfit(rs, ss, 1)
    if abs(s1) < FPG_MIN_GRAD: return None
    upper = [s for r, s in good if r < 0.5]
    lower = [(r, s) for r, s in good if r > 0.6]
    if not upper or not lower: return None
    medUpper = median(upper)
    medLower = median([s for r, s in lower])
    if abs(medUpper) < FPG_MIN_HALF_SLOPE or abs(medLower) < FPG_MIN_HALF_SLOPE: return None
    if (medUpper > 0) == (medLower > 0): return None
    s0 = float(s0); s1 = float(s1)
    if new_logic:
        dnAbs = abs(medLower)
        if dnAbs >= FPG_MIN_UNDERFIX:
            gain = min(dnAbs / FPG_TARGET_SLOPE, FPG_MAX_GAIN)
            rLoMean = mean([r for r, s in lower])
            if rLoMean > 0.3:
                extra = (gain - 1.0) * dnAbs / rLoMean
                if (s1 < 0 and extra > 0) or (s1 > 0 and extra < 0):
                    s1 += -extra if s1 < 0 else extra
    smax = max(abs(s0), abs(s0 + s1))
    lim = FPG_MAX_SHIFT_RATIO * h
    maxShift = smax * w / 2.0
    if maxShift > lim:
        g = lim / maxShift
        s0 *= g; s1 *= g
    if abs(s1) * w / 2.0 < 1.0: return None
    return (s0, s1)


def mean(x):
    return float(np.mean(x))


def apply(gray, s0, s1):
    h, w = gray.shape
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    r = yy / (h - 1.0)
    dy = np.clip((s0 + s1 * r) * (xx - w / 2.0), -h * 0.12, h * 0.12)
    mapy = np.clip(yy + dy, 0, h - 1).astype(np.float32)
    return cv2.remap(gray, xx, mapy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


def main():
    gray = cv2.imread(os.path.join(D, 'fp_current_dwgray.png'), 0)
    h, w = gray.shape
    gl = glyph_slopes(gray)
    # proj rMax: use known value from jvmcheck diag (approx); approximate via
    # projection gaps — for p64 proj rMax≈0.487 per session notes.
    PROJ_RMAX = 0.487
    old = estimate_full_page_twist(gl, PROJ_RMAX, h, w, new_logic=False)
    new = estimate_full_page_twist(gl, PROJ_RMAX, h, w, new_logic=True)
    print('old field:', np.round(old, 4))
    print('new field:', np.round(new, 4))

    for tag, co in [('old', old), ('new', new)]:
        out = apply(gray, co[0], co[1])
        sl = glyph_slopes(out)
        up = [v for r, v in sl if 0.15 < r < 0.45]
        dn = [v for r, v in sl if r > 0.62]
        print('%s: up-med=%+.4f(n=%d) dn-med=%+.4f(n=%d)' % (
            tag, median(up), len(up), median(dn), len(dn)))

    # 下半页肉眼对比：old | new | WPS
    wps = cv2.imread(os.path.join(D, 'wps_work.png'), 0)
    wps = cv2.resize(wps, (w, h), interpolation=cv2.INTER_AREA)
    ga = apply(gray, old[0], old[1]); gb = apply(gray, new[0], new[1])
    ya, W = int(h * 0.62), 700
    def crop(x):
        c = x[ya:, :]
        return cv2.resize(c, (W, int(c.shape[0]*W/c.shape[1])), interpolation=cv2.INTER_CUBIC)
    labels = ['old', 'new', 'WPS']
    panels = []
    for i, p in enumerate([crop(ga), crop(gb), crop(wps)]):
        cv2.putText(p, labels[i], (6, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0,0,0), 2)
        panels.append(p)
    Hs = max(p.shape[0] for p in panels)
    sep = np.full((Hs, 10), 200, np.uint8)
    def pad(x):
        o = np.full((Hs, x.shape[1]), 255, np.uint8); o[:x.shape[0]] = x; return o
    img = pad(panels[0])
    for p in panels[1:]:
        img = np.hstack([img, sep, pad(p)])
    cv2.imwrite(os.path.join(D, 'kotlin_gain_lower.png'), img)
    print('saved kotlin_gain_lower.png')


if __name__ == '__main__':
    main()
