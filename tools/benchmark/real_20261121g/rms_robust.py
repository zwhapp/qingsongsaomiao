#!/usr/bin/env py
# -*- coding: utf-8 -*-
"""鲁棒验收量尺（发布版正式口径）：Theil-Sen + inlier 重拟合，免字高硬阈值。

取代 rms_char.py 的启发式筛选（0.80H~1.25H + area>=0.15H² + 上四分位字高）。
那套阈值的问题：跨页/跨分辨率要人工校准，且把"碎片"和"标点"用尺寸硬切，
遇到字号变化或粘连就失效。

新口径（全部来自公开社区可复现算法，无启发式尺寸阈值）：
  1) 候选连通域只用宽高比 + 绝对像素约束（0.35<=ww/hh<=3.5, 10<=hh<=0.05H）；
     不用"字高相对阈值"筛标点/碎片。
  2) Theil-Sen 估斜率 b（pairwise median slope，崩溃点 29%，
     见 scikit-learn RANSAC/TheilSen 文档）：标点/碎片作为 y 离群被自动忽略。
  3) MAD 定内点带：s=1.4826*median|r-median(r)|，inlier = |r|<=3s。
  4) 在 inlier 上 OLS 重拟合（linear-ransac, MIT 的 "final OLS refit"）提精度。
  5) rms = inlier 残差 std；同时报角度、二次残差、sag 供曲率分析。

选择依据（robust_fit_synthetic.py，200 次/档）：
  - 无污染：OLS/Theil/RANSAC/IRLS 角度误差均 <0.04°
  - 14%~36% 标点/碎片污染：OLS 角度误差 0.16°~0.31°、离群识别 IoU 0.86→0.64；
    Theil-Sen 全程 <0.08°、IoU=1.00
  真实样本（robust_fit_compare.py）：Theil inlier-rms 与硬筛选基准吻合
    （NEW 6.16 vs 5.82、WPS 1.60 vs 1.18），且 RANSAC 在 OLD 页失效、
    IRLS 在部分页残差偏大 → 选 Theil-Sen。
  性能：单行 n≈22~37，Theil-Sen 为 O(n²)=231~666 对斜率，离线微秒级；
    本量尺仅离线运行，app 运行时零开销。

用法：py rms_robust.py                              跑全部样本（基线回归）
      py rms_robust.py --dump                      打印每字明细
      py rms_robust.py --file X.png --cy 3218      验收单图（模拟器 dump 产物）
      py rms_robust.py --file X.png --cy 3218 --accept --base WPS
                                                   输出结构化验收判定

--accept 判定口径（比值 = 待测 lin / 基线 lin，必须与基线同分辨率同量尺）：
  ratio <= 1.5   PASS      与基线同档
  1.5 < ratio <= 2.5 MARGINAL 接近但未达
  ratio > 2.5    FAIL      明显高于基线
默认基线 WPS lin=1.25；--base NEW 用 5.22；也可直接传数值。
"""
import cv2
import numpy as np
import os
import sys

D = os.path.dirname(os.path.abspath(__file__))
CASES = [
    ('OLD',  'up2_up2_out.png',                 3213),
    ('V4',   'angtable4_angtable_p2_out.png',    3209),
    ('NEW',  'lac6_rawangle_angtable_p2_out.png',3218),
    ('R2',   'rounds2_angtable_p2_out.png',      3218),
    ('WPS',  'wps_pair_wps.jpg',                 1610),
]


def candidates(img, cy, half=50):
    h, w = img.shape
    y0, y1 = max(0, cy - half), min(h, cy + half)
    x0, x1 = int(w * 0.05), int(w * 0.78)
    roi = img[y0:y1, x0:x1]
    bw = cv2.threshold(roi, 150, 255, cv2.THRESH_BINARY_INV)[1]
    n, lab, st, ce = cv2.connectedComponentsWithStats(bw)
    pts = []
    for i in range(1, n):
        x, y, ww, hh, a = st[i]
        if a < 25 or hh <= 0:
            continue
        if not (0.35 <= ww / hh <= 3.5):
            continue
        if not (10 <= hh <= 0.05 * h):
            continue
        pts.append((x + ww / 2, y + 0.06 * hh + y0))
    pts.sort()
    if len(pts) < 6:
        return None
    xs = np.array([p[0] for p in pts], dtype=np.float64)
    ys = np.array([p[1] for p in pts], dtype=np.float64)
    lo = xs.min() + 0.05 * (xs.max() - xs.min())
    hi = xs.max() - 0.05 * (xs.max() - xs.min())
    m = (xs >= lo) & (xs <= hi)
    return xs[m], ys[m]


def theil_sen(xs, ys):
    n = len(xs)
    slopes = np.empty(n * (n - 1) // 2, dtype=np.float64)
    k = 0
    for i in range(n):
        dx = xs[i + 1:] - xs[i]
        ok = np.abs(dx) > 1e-6
        dy = ys[i + 1:] - ys[i]
        m = ok.sum()
        slopes[k:k + m] = dy[ok] / dx[ok]
        k += m
    slopes = slopes[:k]
    if k == 0:
        return 0.0, float(np.median(ys))
    b = float(np.median(slopes))
    a = float(np.median(ys - b * xs))
    return b, a


def measure(img, cy, half=50, dump=False, tag=''):
    pts = candidates(img, cy, half)
    if pts is None:
        return None
    xs, ys = pts
    b, a = theil_sen(xs, ys)
    r = ys - (b * xs + a)
    s = 1.4826 * np.median(np.abs(r - np.median(r))) + 1e-9
    inl = np.abs(r) <= 3.0 * s
    if inl.sum() < 6:
        return None
    # inlier 上 OLS 重拟合
    A = np.vstack([xs[inl], np.ones(inl.sum())]).T
    c = np.linalg.lstsq(A, ys[inl], rcond=None)[0]
    r2 = ys[inl] - A @ c
    lin = float(np.sqrt((r2 ** 2).mean()))
    ang = float(np.degrees(np.arctan(c[0])))
    # 二次残差 / sag（仅 inlier）
    xi, yi = xs[inl], ys[inl]
    A2 = np.vstack([xi ** 2, xi, np.ones_like(xi)]).T
    c2 = np.linalg.lstsq(A2, yi, rcond=None)[0]
    quad = float(np.sqrt(((yi - A2 @ c2) ** 2).mean()))
    span = xi.max() - xi.min()
    sag = float(c2[0] * (span / 2) ** 2)
    if dump:
        print('  [%s] cand=%d inlier=%d/%d b=%.5f a=%.2f MAD=%.2f' %
              (tag, len(xs), inl.sum(), len(xs), c[0], c[1], s))
        order = np.argsort(np.abs(r))[::-1][:6]
        for j in order:
            mark = 'KEEP' if inl[j] else 'OUT '
            print('    %s x=%6.0f top=%7.1f resid=%+6.1f' %
                  (mark, xs[j], ys[j], r[j]))
    return dict(ang=ang, lin=lin, quad=quad, sag=sag,
                n=int(inl.sum()), n_all=len(xs))


BASE_LIN = {'WPS': 1.25, 'NEW': 5.22, 'R2': 5.22, 'OLD': 4.91}


def judge(lin, base_lin):
    """返回 (verdict, ratio)。判定口径见文件头 --accept 说明。"""
    if base_lin is None or base_lin <= 0:
        return ('NA', 0.0)
    ratio = lin / base_lin
    if ratio <= 1.5:
        v = 'PASS'
    elif ratio <= 2.5:
        v = 'MARGINAL'
    else:
        v = 'FAIL'
    return (v, ratio)


def main():
    args = sys.argv[1:]
    dump = '--dump' in args
    # 单图验收模式：--file PATH --cy N [--tag TAG] [--accept] [--base WPS|NEW|数值]
    if '--file' in args:
        fp = args[args.index('--file') + 1]
        cy = int(args[args.index('--cy') + 1]) if '--cy' in args else None
        tag = args[args.index('--tag') + 1] if '--tag' in args else 'SIM'
        half = int(args[args.index('--half') + 1]) if '--half' in args else 50
        im = cv2.imread(fp, 0)
        if im is None:
            print('MISSING', fp)
            return
        if cy is None:  # 未给 cy：按图高比例估算（p2 目标行 3218/4020≈0.80）
            cy = int(im.shape[0] * 3218 / 4020)
            print('[info] 未指定 --cy，按比例估算 cy=%d（p2 样张建议 3218）' % cy)
        res = measure(im, cy, half=half, dump=dump, tag=tag)
        if res is None:
            print(tag, 'none (candidate<6 or inlier<6)')
            return
        print('%-5s %+7.2f %7.2f %7.2f %+8.1f %2d/%2d %7.2f' %
              (tag, res['ang'], res['lin'], res['quad'], res['sag'],
               res['n'], res['n_all'], res['lin']))
        if '--accept' in args:
            bs = args[args.index('--base') + 1] if '--base' in args else 'WPS'
            base_lin = BASE_LIN.get(bs)
            if base_lin is None:
                try:
                    base_lin = float(bs)
                except ValueError:
                    base_lin = None
            v, ratio = judge(res['lin'], base_lin)
            print('  VERDICT vs %s(base %.2f): %s ratio=%.2fx' %
                  (bs, base_lin if base_lin else -1, v, ratio))
        return

    # 批量基线回归模式
    print('%-5s %7s %7s %7s %8s %6s %7s' %
          ('tag', 'ang', 'lin', 'quad', 'sag', 'n', 'lin/H'))
    for tag, fn, cy in CASES:
        im = cv2.imread(os.path.join(D, fn), 0)
        if im is None:
            print(tag, 'MISSING', fn)
            continue
        res = measure(im, cy, dump=dump, tag=tag)
        if res is None:
            print(tag, 'none')
            continue
        # H 用 inlier 的字高不可得，改报 lin 绝对值；lin/H 由调用方对照
        print('%-5s %+7.2f %7.2f %7.2f %+8.1f %2d/%2d %7.2f' %
              (tag, res['ang'], res['lin'], res['quad'], res['sag'],
               res['n'], res['n_all'], res['lin']))


if __name__ == '__main__':
    main()
