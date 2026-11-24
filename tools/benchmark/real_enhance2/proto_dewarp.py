# -*- coding: utf-8 -*-
"""原型：行基线驱动的纠偏 + 曲面展平（对标 WPS 的直线度）。

流程
1) 灰阶 → 背景归一化 → 自适应二值，去长直线/独立噪块
2) 行投影切行 → 每行取"列向墨迹中心/顶端"轮廓
3) 全行联合估倾斜角 → 旋转
4) 竖条带 × 行 的位移场 dy(x,y)：每条带内按行取轮廓，行基线取跨条带中值，
   dy = 轮廓 - 基线；逐条带做线性回归 dy(y)=a+b·y 并平滑外推
5) remap 校正，重复 1 次消残差

用法：
  python proto_dewarp.py <in> <out.png> [--skew 1] [--passes 2]
"""
import sys

import cv2
import numpy as np


def ink_mask(gray):
    """背景归一化后的墨迹掩码。"""
    bg = cv2.GaussianBlur(gray, (0, 0), max(3, min(gray.shape) * 0.02))
    norm = cv2.divide(gray, bg, scale=255)
    bw = cv2.adaptiveThreshold(
        norm, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 41, 12
    )
    # 去掉细长连通域（书脊线/表格线/边框）
    n, lab, st, _ = cv2.connectedComponentsWithStats(bw, 8)
    h, w = bw.shape
    keep = np.ones(n, bool)
    keep[0] = False
    for i in range(1, n):
        x, y, cw, ch, a = st[i]
        if (ch > h * 0.25 and cw <= max(6, w * 0.012)) or (cw > w * 0.5 and ch <= max(4, h * 0.006)):
            keep[i] = False
        elif a < 12:
            keep[i] = False
    return np.where(keep[lab], 255, 0).astype(np.uint8)


def row_bands(ink, min_ratio=0.012, max_h_ratio=0.09):
    h, w = ink.shape
    proj = (ink > 0).sum(1)
    thr = max(4, int(w * min_ratio))
    on = proj > thr
    bands, y = [], 0
    while y < h:
        if on[y]:
            y0 = y
            while y < h and on[y]:
                y += 1
            if 6 <= y - y0 <= h * max_h_ratio:
                bands.append((y0, y))
        else:
            y += 1
    return bands


def profiles(ink, bands, nstrips):
    """返回 (rows, xc, tops[nrows, nstrips], ok[nrows, nstrips])。"""
    h, w = ink.shape
    edges = np.linspace(0, w, nstrips + 1).astype(int)
    xc = (edges[:-1] + edges[1:]) / 2.0
    tops = np.full((len(bands), nstrips), np.nan)
    ok = np.zeros((len(bands), nstrips), bool)
    sub = (ink > 0)
    for i, (y0, y1) in enumerate(bands):
        pad0, pad1 = max(0, y0 - 4), min(h, y1 + 4)
        seg = sub[pad0:pad1]
        for j in range(nstrips):
            a, b = edges[j], edges[j + 1]
            band = seg[:, a:b]
            if band.sum() < max(8, (b - a) * 0.8):
                continue
            col = band.sum(0)
            valid = col > max(1, (pad1 - pad0) * 0.04)
            if valid.sum() < (b - a) * 0.5:
                continue
            ys = np.where(band.any(1))[0]
            tops[i, j] = ys.mean() + pad0
            ok[i, j] = True
    return tops, ok, xc


def skew_from_profiles(tops, ok, xc):
    """各行的斜率取中值 → 弧度。"""
    slopes = []
    for i in range(tops.shape[0]):
        m = ok[i]
        if m.sum() < 4:
            continue
        u = xc[m]
        v = tops[i][m]
        if np.ptp(u) < 1:
            continue
        k = np.polyfit(u, v, 1)[0]
        slopes.append(k)
    if not slopes:
        return 0.0
    return float(np.degrees(np.arctan(np.median(slopes))))


def rotate(img, deg, border=255):
    h, w = img.shape[:2]
    M = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), deg, 1.0)
    return cv2.warpAffine(img, M, (w, h), flags=cv2.INTER_CUBIC,
                          borderMode=cv2.BORDER_CONSTANT, borderValue=border)


def build_field(tops, ok, xc, h, w, max_shift_ratio=0.04):
    """dy(x,y) 场：逐条带 dy(y)=a+b·y，跨条带平滑。"""
    nrows, nstrips = tops.shape
    if nrows < 4:
        return None
    with np.errstate(all="ignore"):
        base = np.nanmedian(np.where(ok, tops, np.nan), axis=1)
    if np.isnan(base).any():
        idx = np.where(~np.isnan(base))[0]
        if len(idx) < 4:
            return None
        base = np.interp(np.arange(nrows), idx, base[idx])
    dy = tops - base[:, None]
    dy[~ok] = np.nan

    # 逐条带线性拟合 dy(y)：用行号作自变量
    ys = np.arange(nrows, dtype=np.float64)
    a = np.zeros(nstrips)
    b = np.zeros(nstrips)
    for j in range(nstrips):
        m = ~np.isnan(dy[:, j])
        if m.sum() >= 3:
            A = np.vstack([ys[m], np.ones(m.sum())]).T
            b[j], a[j] = np.linalg.lstsq(A, dy[m, j], rcond=None)[0]
        else:
            a[j] = np.nan
            b[j] = np.nan
    good = ~np.isnan(a)
    if good.sum() < 3:
        return None
    a = np.interp(np.arange(nstrips), np.where(good)[0], a[good])
    b = np.interp(np.arange(nstrips), np.where(good)[0], b[good])
    # 平滑（3 点），抑制单条带噪声
    k = np.array([0.25, 0.5, 0.25])
    a = np.convolve(a, k, mode="same")
    b = np.convolve(b, k, mode="same")
    # 端点收缩到 0（页面左右边缘不应被平移）
    lim = max(2.0, h * max_shift_ratio)
    a = np.clip(a, -lim, lim)
    b = np.clip(b, -2.0 * lim / max(1, nrows - 1), 2.0 * lim / max(1, nrows - 1))

    # 组装稠密场
    xs = np.arange(w, dtype=np.float32)
    ygrid = np.arange(h, dtype=np.float32)
    aa = np.interp(xs, xc, a).astype(np.float32)
    bb = np.interp(xs, xc, b).astype(np.float32)
    ridx = ygrid * (nrows - 1) / max(1.0, h - 1)
    field = aa[None, :] + bb[None, :] * ridx[:, None]
    return field.astype(np.float32)


def dewarp(gray, nstrips=18, passes=2, verbose=True):
    cur = gray.copy()
    for p in range(passes):
        ink = ink_mask(cur)
        bands = row_bands(ink)
        if len(bands) < 4:
            break
        tops, ok, xc = profiles(ink, bands, nstrips)
        deg = skew_from_profiles(tops, ok, xc)
        if abs(deg) > 0.15 and p == 0:
            cur = rotate(cur, -deg)
            if verbose:
                print("  pass%d 纠偏 %.2f°" % (p, -deg))
            ink = ink_mask(cur)
            bands = row_bands(ink)
            tops, ok, xc = profiles(ink, bands, nstrips)
        h, w = cur.shape
        field = build_field(tops, ok, xc, h, w)
        if field is None:
            break
        if verbose:
            print("  pass%d 行数=%d 位移场 |max|=%.1fpx" % (p, len(bands), float(np.abs(field).max())))
        xs, ys = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
        cur = cv2.remap(cur, xs, ys + field, cv2.INTER_CUBIC,
                        borderMode=cv2.BORDER_REPLICATE)
    return cur


def main():
    args = [a for a in sys.argv[1:]]
    src, dst = args[0], args[1]
    nstrips = 18
    passes = 2
    for i, a in enumerate(args):
        if a == "--strips":
            nstrips = int(args[i + 1])
        if a == "--passes":
            passes = int(args[i + 1])
    g = cv2.imread(src, cv2.IMREAD_GRAYSCALE)
    out = dewarp(g, nstrips, passes)
    cv2.imwrite(dst, out)


if __name__ == "__main__":
    main()
