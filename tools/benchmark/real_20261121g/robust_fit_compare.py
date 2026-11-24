#!/usr/bin/env py
# -*- coding: utf-8 -*-
"""对比测试：鲁棒拟合 vs 当前 OLS 口径，用于改善 RMS 计算。

背景（2026-11-23）：
  rms_char.py 用"字高上四分位 + 0.80H~1.25H + area>=0.15H²"的硬筛选
  剔除标点/碎片，再 OLS 拟合。这套阈值是启发式的、跨页需人工校准 cy。
  本测试验证：公开社区常见的鲁棒拟合（Theil-Sen / RANSAC-MAD /
  Tukey-biweight IRLS）能否在【不依赖字高硬阈值】的情况下，
  从含标点/碎片的全候选点里自动得到接近 glyph-only 真值的 rms。

参考实现（MIT/公开）：
  - RANSAC-MAD: github.com/Beneficial01/linear-ransac
                阈值=1.4826*MAD(y)，自适应迭代，inlier 上 OLS 重拟合
  - Tukey IRLS: github.com/ceholden/yatsm robust_fit.py
                bisquare c=4.685, scale=MAD/0.6745, 迭代到收敛
  - Theil-Sen : scikit-learn RANSAC/TheilSen 文档（pairwise median slope）

口径：
  对每个版本，提取目标行的【全候选连通域】字顶点（含标点/碎片），
  不做字高硬筛选，只保留 rms_char.py 的候选几何约束 + 去首尾5%。
  然后四种拟合各算：ang / all-point-rms / inlier-rms / inlier 数。
  基准 = rms_char.py 的 glyph-only OLS（硬筛选后）。

用法：py robust_fit_compare.py
"""
import cv2
import numpy as np
import os

D = os.path.dirname(os.path.abspath(__file__))
CASES = [
    ('OLD', 'up2_up2_out.png',                 3213),
    ('V4',  'angtable4_angtable_p2_out.png',    3209),
    ('NEW', 'lac6_rawangle_angtable_p2_out.png',3218),
    ('R2',  'rounds2_angtable_p2_out.png',      3218),
    ('WPS', 'wps_pair_wps.jpg',                 1610),
]

SEED = 20261123


def extract_points(img, cy, half=50, glyph_only=False):
    """返回目标行候选字顶点 (xs, ys)。glyph_only=True 时用 rms_char 硬筛选。"""
    h, w = img.shape
    y0, y1 = max(0, cy - half), min(h, cy + half)
    x0, x1 = int(w * 0.05), int(w * 0.78)
    roi = img[y0:y1, x0:x1]
    bw = cv2.threshold(roi, 150, 255, cv2.THRESH_BINARY_INV)[1]
    n, lab, st, ce = cv2.connectedComponentsWithStats(bw)
    cand = []
    for i in range(1, n):
        x, y, ww, hh, a = st[i]
        if a < 25 or hh <= 0:
            continue
        ar = ww / hh
        if not (0.35 <= ar <= 3.5):
            continue
        if not (10 <= hh <= 0.05 * h):
            continue
        cand.append((x + ww / 2, y + 0.06 * hh + y0, hh, ww, a))
    if len(cand) < 8:
        return None
    if glyph_only:
        H = float(np.percentile([c[2] for c in cand], 75))
        cand = [c for c in cand
                if 0.80 * H <= c[2] <= 1.25 * H and c[4] >= 0.15 * H * H]
        if len(cand) < 6:
            return None
    cand.sort()
    xs = np.array([c[0] for c in cand], dtype=np.float64)
    ys = np.array([c[1] for c in cand], dtype=np.float64)
    lo = xs.min() + 0.05 * (xs.max() - xs.min())
    hi = xs.max() - 0.05 * (xs.max() - xs.min())
    m = (xs >= lo) & (xs <= hi)
    xs, ys = xs[m], ys[m]
    if len(xs) < 6:
        return None
    return xs, ys


def ols(xs, ys):
    A = np.vstack([xs, np.ones_like(xs)]).T
    c = np.linalg.lstsq(A, ys, rcond=None)[0]
    r = ys - A @ c
    return c, r, np.ones(len(xs), bool)


def theil_sen(xs, ys):
    """pairwise median slope + median intercept，崩溃点约 29%。"""
    n = len(xs)
    slopes = []
    for i in range(n):
        for j in range(i + 1, n):
            dx = xs[j] - xs[i]
            if dx != 0:
                slopes.append((ys[j] - ys[i]) / dx)
    if not slopes:
        return ols(xs, ys)
    b = float(np.median(slopes))
    a = float(np.median(ys - b * xs))
    pred = b * xs + a
    r = ys - pred
    # inlier: |r| <= 3*MAD  (Theil-Sen 自身已鲁棒，这里仅给 rms 口径用)
    s = 1.4826 * np.median(np.abs(r - np.median(r))) + 1e-9
    inl = np.abs(r) <= 3.0 * s
    return np.array([b, a]), r, inl


def ransac_mad(xs, ys, seed=SEED, min_trials=50, max_trials=2000, p=0.99):
    """RANSAC：阈值=1.4826*MAD(y)，自适应迭代，inlier 上 OLS 重拟合。"""
    n = len(xs)
    thr = 1.4826 * np.median(np.abs(ys - np.median(ys))) + 1e-9
    rng = np.random.default_rng(seed)
    best_inl, best_n = None, -1
    trials = 0
    while trials < max_trials:
        i, j = rng.choice(n, 2, replace=False)
        dx = xs[j] - xs[i]
        if dx == 0:
            trials += 1
            continue
        b = (ys[j] - ys[i]) / dx
        a = ys[i] - b * xs[i]
        r = np.abs(ys - (b * xs + a))
        inl = r <= thr
        cnt = int(inl.sum())
        if cnt > best_n:
            best_n, best_inl = cnt, inl
            # 自适应停止：w=inlier 比例，N >= log(1-p)/log(1-w^m)
            w = cnt / n
            if w > 0:
                need = int(np.ceil(np.log(1 - p) / np.log(max(1 - w ** 2, 1e-9))))
                need = max(min_trials, min(need, max_trials))
            else:
                need = max_trials
        trials += 1
        if trials >= need:
            break
    c, r, _ = ols(xs[best_inl], ys[best_inl])
    full_r = ys - (c[0] * xs + c[1])
    return c, full_r, best_inl


def tukey_irls(xs, ys, c_tune=4.685, maxiter=50, tol=1e-8):
    """Tukey bisquare IRLS (yatsm/robust_fit.py)：scale=MAD/0.6745。"""
    A = np.vstack([xs, np.ones_like(xs)]).T
    beta, _, _, _ = np.linalg.lstsq(A, ys, rcond=None)
    r = ys - A @ beta
    scale = np.median(np.abs(r - np.median(r))) / 0.6745 + 1e-9
    for _ in range(maxiter):
        u = r / scale
        w = (np.abs(u) < c_tune) * (1 - (u / c_tune) ** 2) ** 2
        sw = np.sqrt(w)
        beta_new, _, _, _ = np.linalg.lstsq(A * sw[:, None], ys * sw, rcond=None)
        r_new = ys - A @ beta_new
        scale = np.median(np.abs(r_new - np.median(r_new))) / 0.6745 + 1e-9
        if np.max(np.abs(beta_new - beta)) < tol:
            beta, r = beta_new, r_new
            break
        beta, r = beta_new, r_new
    inl = w > 1e-6
    return beta, r, inl


def stats(xs, ys, c, r, inl):
    return dict(ang=float(np.degrees(np.arctan(c[0]))),
                rms_all=float(np.sqrt((r ** 2).mean())),
                rms_in=float(np.sqrt((r[inl] ** 2).mean())) if inl.sum() else 0.0,
                n_in=int(inl.sum()), n=len(xs))


METHODS = [('OLS',   lambda x, y: ols(x, y)),
           ('Theil', lambda x, y: theil_sen(x, y)),
           ('RANSAC',lambda x, y: ransac_mad(x, y)),
           ('IRLS',  lambda x, y: tukey_irls(x, y))]


def main():
    print('%-5s %-9s %6s %8s %8s %8s %6s' %
          ('tag', 'method', 'H', 'ang', 'rms_all', 'rms_in', 'inlier'))
    for tag, fn, cy in CASES:
        im = cv2.imread(os.path.join(D, fn), 0)
        if im is None:
            print(tag, 'MISSING', fn)
            continue
        pts_all = extract_points(im, cy, glyph_only=False)
        pts_glyph = extract_points(im, cy, glyph_only=True)
        if pts_all is None or pts_glyph is None:
            print(tag, 'no points')
            continue
        # 基准：glyph-only OLS
        gx, gy = pts_glyph
        _, gr, _ = ols(gx, gy)
        base = float(np.sqrt((gr ** 2).mean()))
        H = ''
        xs, ys = pts_all
        print('-' * 62)
        print('%s  (全候选点 n=%d, glyph-only基准 rms=%.2f)' % (tag, len(xs), base))
        for name, fn_fit in METHODS:
            c, r, inl = fn_fit(xs, ys)
            s = stats(xs, ys, c, r, inl)
            print('  %-7s %6s %+7.2f %8.2f %8.2f  %d/%d' %
                  (name, '', s['ang'], s['rms_all'], s['rms_in'], s['n_in'], s['n']))


if __name__ == '__main__':
    main()
