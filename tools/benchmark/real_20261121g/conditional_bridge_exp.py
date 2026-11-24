# -*- coding: utf-8 -*-
"""P1-2 条件式桥接离线实验。

全局形态学 CLOSE 在最终二值图上会粘连字（历史已否决）。本实验试"只在稀疏
小字区桥接"：用局部墨密度找稀疏区，仅在那里用矩形核，密集正文区保持原样。
判定：rms_robust lin 不恶化 + CC25 不腰斩 + 肉眼 A/B 不糊。
"""
import cv2
import numpy as np
import os
import sys

D = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, D)
import rms_robust as R

BASE = os.path.join(D, 'gate_out.png')
CY = 3218


def stats(im, tag):
    r = R.measure(im, CY)
    inkmask = (im < 128).astype(np.uint8)  # 1=墨
    ink = float(inkmask.mean())
    n, _, st, _ = cv2.connectedComponentsWithStats(inkmask, 8)
    cc = int((st[1:, cv2.CC_STAT_AREA] >= 25).sum())
    if r:
        print('%-18s lin=%5.2f ang=%+5.2f quad=%5.2f sag=%+6.1f n=%2d/%2d ink=%.4f cc25=%d'
              % (tag, r['lin'], r['ang'], r['quad'], r['sag'],
                 r['n'], r['n_all'], ink, cc))
    else:
        print('%-18s MEASURE-NONE ink=%.4f cc25=%d' % (tag, ink, cc))
    return r, cc


def local_density(inkmask, win=41):
    """局部墨密度（0~1）。win 取 41px ≈ 一个字高量级。"""
    return cv2.boxFilter(inkmask.astype(np.float32), cv2.CV_32F, (win, win),
                         normalize=True)


def conditional_close(base, k, dens_thr, win=41):
    """只在密度 < dens_thr 的稀疏区用矩形 k×k CLOSE，其余保持 base。

    全程用 1=墨 / 0=白 掩膜：cv2 形态学在 0/255 图上方向易反，0/1 墨掩膜
    的 MORPH_CLOSE = 膨胀后腐蚀，作用是填补墨内微隙，实测新增墨而零丢失。
    """
    inkmask = (base < 128).astype(np.uint8)  # 1=墨
    dens = local_density(inkmask, win)
    ker = cv2.getStructuringElement(cv2.MORPH_RECT, (k, k))
    closed = cv2.morphologyEx(inkmask, cv2.MORPH_CLOSE, ker)
    sparse = dens < dens_thr
    out_ink = np.where(sparse, closed, inkmask).astype(np.uint8)  # 1=墨
    out = np.where(out_ink > 0, 0, 255).astype(np.uint8)  # 转回 0=墨/255=白
    return out, float(sparse.mean())


if __name__ == '__main__':
    base = cv2.imread(BASE, cv2.IMREAD_GRAYSCALE)
    print('=== 基线 ===')
    r0, cc0 = stats(base, 'BASE')

    print()
    print('=== 条件式桥接：只在稀疏区(密度<thr)用矩形核 ===')
    results = []
    for k in (3, 4):
        for thr in (0.03, 0.06, 0.10):
            out, frac = conditional_close(base, k, thr)
            tag = 'k%d_d%.2f_%.0f%%' % (k, thr, frac * 100)
            r, cc = stats(out, tag)
            if r:
                lin_ok = r['lin'] <= r0['lin'] * 1.2
                cc_ok = cc >= cc0 * 0.8
                results.append((tag, lin_ok and cc_ok, r['lin'], cc))

    print()
    ok = [x for x in results if x[1]]
    print('同时满足 lin<=1.2x 且 CC>=0.8x 的方案: %d/%d' % (len(ok), len(results)))
    for tag, good, lin, cc in sorted(ok, key=lambda x: x[2]):
        print('  OK  %-18s lin=%.2f cc=%d' % (tag, lin, cc))
    if not ok:
        print('  (无) —— 条件式桥接仍未同时满足两道门，按铁律不落地')
