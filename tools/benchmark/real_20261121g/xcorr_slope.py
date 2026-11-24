#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""独立口径：局部互相关测逐行倾斜（对密集线框文字稳定， complement 单字法）。

对文字行带，取左 1/3 与右 1/3 的竖直投影液面，做垂直平移互相关，
找使两者对齐的 dy；slope = dy / (水平间距)。正值=右端低。
不受连通域筛选/表格线连通影响。
"""
import cv2, numpy as np, os
D = os.path.dirname(os.path.abspath(__file__))


def row_bands(gray):
    """用竖直投影找文字行带（允许宽行），限高避免整块。"""
    h, w = gray.shape
    ink = (gray < 170).astype(np.uint8)
    proj = ink.sum(1)
    sm = cv2.blur(proj.reshape(-1, 1).astype(np.float32), (1, 9)).ravel()
    thr = max(3, w * 0.02)
    bands = []
    y = 0
    while y < h:
        if sm[y] > thr:
            y0 = y
            while y < h and sm[y] > thr:
                y += 1
            y1 = y
            if y1 - y0 >= 6:
                bands.append((y0, y1))
        else:
            y += 1
    return bands


def band_slope_xcorr(gray, y0, y1, maxshift=None):
    h, w = gray.shape
    sub = (gray[max(0, y0 - 4):min(h, y1 + 4), :] < 170).astype(np.float32)
    if maxshift is None:
        maxshift = min(sub.shape[0] - 5, int((y1 - y0) * 1.0) + 4)
        maxshift = max(2, maxshift)
    if sub.shape[0] < 5:
        return None
    # 左右两个窗口（各取 x 的 18%~38% 与 62%~82%），避开页边
    L = sub[:, int(w * 0.16):int(w * 0.38)].sum(1)
    R = sub[:, int(w * 0.62):int(w * 0.84)].sum(1)
    if L.sum() < 8 or R.sum() < 8:
        return None
    # 去均值，垂直互相关
    l = L - L.mean(); r = R - R.mean()
    best, bd = -1e18, 0
    for d in range(-maxshift, maxshift + 1):
        if d >= 0:
            a = l[:len(l) - d] if d else l
            b = r[d:]
        else:
            a = l[-d:]
            b = r[:len(r) + d]
        if len(a) < 4 or len(b) < 4:
            continue
        v = float(np.dot(a, b))
        if v > best:
            best, bd = v, d
    dx = (0.72 - 0.27) * w  # 左右窗口中心的水平间距
    return (y0 + y1) / 2.0, bd / dx


def measure(gray, tag):
    bands = row_bands(gray)
    h, w = gray.shape
    res = []
    for y0, y1 in bands:
        r = band_slope_xcorr(gray, y0, y1)
        if r and (y1 - y0) < h * 0.12:
            res.append(r)
    up = [abs(s) for y, s in res if 0.15 * h < y < 0.55 * h]
    low = [abs(s) for y, s in res if y >= 0.55 * h]
    print(f'\n[{tag}] rows={len(res)} 上半|s|中位={np.median(up) if up else 0:.4f} 下半|s|中位={np.median(low) if low else 0:.4f}')
    for y, s in res:
        if y >= 0.55 * h:
            print(f'  y={y/h:.3f} slope={s:+.4f}')
    return res


def main():
    files = {
        '原始dwgray': 'dump_p64_dwgray.png',
        '线性场': 'nl_out_linear.png',
        '二次场': 'nl_out_quad.png',
        '插值场': 'nl2_out_interp.png',
        '全页场(app)': 'jvm_fp_p64.png',
        'WPS': 'wps_work.png',
    }
    for tag, fn in files.items():
        im = cv2.imread(os.path.join(D, fn), 0)
        if im is None:
            print('missing', fn); continue
        if tag == 'WPS':
            im = cv2.resize(im, (666, 1200), interpolation=cv2.INTER_AREA)
        measure(im, tag)


if __name__ == '__main__':
    main()
