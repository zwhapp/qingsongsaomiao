#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""严格曲率对比：固定归一化 y 采样，不依赖会自动变化的行带切分。

旧 row_compare.py 的缺陷：split_long_bands 在不同图上切出 17/14/36 行，
行数不同 => 统计口径不同 => "74% 改善"是假象。

本脚本对每张图在**完全相同的归一化 y 位置**取水平条带，
用列墨迹重心二次拟合测该处文字行的中段下凹量 c。
同一 y 序列 => 严格可比。
"""
import cv2
import numpy as np
import os
import sys

D = os.path.dirname(os.path.abspath(__file__))
H = 1200
X0, X1 = 0.08, 0.92          # 只看正文横向范围，避开页边
HALF = 14                     # 条带半高（工作尺度）
Y0, Y1, STEP = 0.08, 0.96, 0.02


def load(path):
    im = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    if im is None:
        raise IOError(path)
    return cv2.resize(im, (int(im.shape[1] * H / im.shape[0]), H),
                      interpolation=cv2.INTER_AREA)


def ink_weight(im):
    """墨迹权重：白底黑字 -> 越大越黑。"""
    return (255.0 - im.astype(np.float32)) / 255.0


def row_c_at(im, y):
    """在固定 y 附近的条带内，对每列墨迹垂直重心做二次拟合，
    返回中段 (x=0.5) 相对两端连线的下凹量 c（正=中段更靠下，单位 px@H1200）。"""
    h, w = im.shape
    y0, y1 = max(0, y - HALF), min(h, y + HALF)
    strip = ink_weight(im)[y0:y1, :]
    mass = strip.sum(axis=0)
    cols = np.where(mass > 0.6)[0]
    cols = cols[(cols > X0 * w) & (cols < X1 * w)]
    if len(cols) < 40:
        return None
    idx = np.arange(y0, y1, dtype=np.float64)
    cen = (strip[:, cols] * idx[:, None]).sum(axis=0) / mass[cols]
    x = cols.astype(np.float64) / w
    A = np.vstack([np.ones_like(x), x, x * x]).T
    co, *_ = np.linalg.lstsq(A, cen, rcond=None)
    # 二次曲线在 x=0.5 相对 x=0 与 x=1 连线中点的偏移
    c = co[0] + 0.5 * co[1] + 0.25 * co[2] - (co[0] + 0.5 * (co[0] + co[1] + co[2]))
    return c


def profile(path):
    im = load(path)
    ys = np.arange(int(Y0 * H), int(Y1 * H), int(STEP * H))
    prof = []
    for y in ys:
        c = row_c_at(im, int(y))
        if c is not None:
            prof.append((y / H, c))
    return im, np.array(prof)


def stat(name, path):
    im, prof = profile(path)
    if len(prof) == 0:
        print('%-22s NO ROWS' % name)
        return None
    c = prof[:, 1]
    up = c[prof[:, 0] < 0.5]
    dn = c[prof[:, 0] >= 0.5]
    f = lambda a: np.mean(np.abs(a)) if len(a) else 0.0
    print('%-22s rows=%3d  |c|up=%.2f  |c|down=%.2f  |c|all=%.2f  cRange=[%.1f,%.1f]'
          % (name, len(prof), f(up), f(dn), f(c), c.min(), c.max()))
    return prof


if __name__ == '__main__':
    cases = [
        ('用户 app 输出(旧)', os.path.join(D, 'app.jpg')),
        ('修复前 两程', os.path.join(D, '_cmp_dump_p64_out.png')),
        ('修复后 三程 v78', os.path.join(D, 'dump_p64_out.png')),
        ('WPS 参考', os.path.join(D, 'wps.jpg')),
    ]
    if len(sys.argv) > 1:
        cases = [(os.path.basename(p), p) for p in sys.argv[1:]]
    profs = {}
    for name, p in cases:
        profs[name] = stat(name, p)
    # 严格逐点对比：只比较两图都有有效 c 的 y
    keys = list(profs.keys())
    if len(keys) >= 3:
        a, b = profs[keys[1]], profs[keys[2]]
        if a is not None and b is not None:
            da = {round(float(y), 3): c for y, c in a}
            db = {round(float(y), 3): c for y, c in b}
            common = sorted(set(da) & set(db))
            if common:
                ca = np.array([da[k] for k in common])
                cb = np.array([db[k] for k in common])
                print('\n严格逐点(共同 %d 行)：两程 |c|=%.2f -> 三程 |c|=%.2f  (%.1f%%)'
                      % (len(common), np.mean(np.abs(ca)), np.mean(np.abs(cb)),
                         100 * (1 - np.mean(np.abs(cb)) / max(1e-9, np.mean(np.abs(ca))))))
