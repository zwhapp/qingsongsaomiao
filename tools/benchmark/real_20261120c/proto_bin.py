# -*- coding: utf-8 -*-
"""p58 二值化离线原型：在端侧 preenh 图上复刻去阴影链并比较多种二值化。"""
import os
import sys
import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
BENCH = os.path.normpath(os.path.join(HERE, ".."))
sys.path.insert(0, BENCH)
from ocr_util import ocr_lines, cer  # noqa: E402


def pct(a, p):
    return float(np.percentile(a, p))


def estimate_bg(src, edge, kdiv, kmax, sigmadiv):
    h, w = src.shape[:2]
    scale = edge / float(max(h, w))
    small = cv2.resize(src, None, fx=scale, fy=scale,
                       interpolation=cv2.INTER_AREA) if scale < 1 else src.copy()
    sl = max(small.shape[:2])
    k = max(31, min(sl // kdiv, kmax))
    if k % 2 == 0:
        k += 1
    kern = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    sigma = max(k / sigmadiv, 3.0)
    if small.ndim == 3:
        ch = cv2.split(small)
        ch = [cv2.GaussianBlur(cv2.morphologyEx(c, cv2.MORPH_CLOSE, kern),
                               (0, 0), sigma) for c in ch]
        small = cv2.merge(ch)
    else:
        small = cv2.GaussianBlur(cv2.morphologyEx(small, cv2.MORPH_CLOSE, kern),
                                 (0, 0), sigma)
    if scale < 1:
        small = cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)
    return np.maximum(small, 1.0)


def enhance_gray(bgr):
    bg = estimate_bg(bgr, 1000, 12, 151, 6.0)
    norm = np.clip(bgr.astype(np.float32) / bg * 255.0, 0, 255)

    field = estimate_bg(norm, 600, 8, 151, 8.0)
    fg = cv2.cvtColor(np.clip(field, 0, 255).astype(np.uint8), cv2.COLOR_BGR2GRAY)
    fg = cv2.resize(fg, (160, 160), interpolation=cv2.INTER_AREA)
    p = pct(fg, 85.0)
    if p > 1.0:
        gain = np.clip(p / np.maximum(field, 1e-3), 1.0, 2.6)
        norm = np.clip(norm * gain, 0, 255)

    gray = cv2.cvtColor(np.clip(norm, 0, 255).astype(np.uint8), cv2.COLOR_BGR2GRAY)
    g = cv2.resize(gray, (160, 160), interpolation=cv2.INTER_AREA)
    p = pct(g, 85.0)
    if p > 1.0:
        gray = np.clip(gray.astype(np.float32) * min(252.0 / p, 1.25), 0, 255).astype(np.uint8)
    return gray


def sauvola(gray, k, win=61, R=128.0):
    f = gray.astype(np.float32)
    if win % 2 == 0:
        win += 1
    mean = cv2.boxFilter(f, cv2.CV_32F, (win, win))
    meanSq = cv2.boxFilter(f * f, cv2.CV_32F, (win, win))
    std = np.sqrt(np.maximum(meanSq - mean * mean, 0))
    t = mean * (1 - k) + mean * std * k / R
    return f < t


def closure(strong, weak, iters=64):
    ker = np.ones((3, 3), np.uint8)
    seed = strong.copy()
    for _ in range(iters):
        grown = cv2.dilate(seed.astype(np.uint8), ker) > 0
        grown = grown & weak
        if np.array_equal(grown, seed):
            break
        seed = grown
    return seed


def to_img(ink):
    return np.where(ink, 0, 255).astype(np.uint8)


def stats(ink, ref_text):
    img = to_img(ink)
    lines = ocr_lines(cv2.cvtColor(img, cv2.COLOR_GRAY2BGR))
    txt = ''.join(t for t, _, _ in lines)
    conf = float(np.mean([s for _, s, _ in lines])) if lines else 0.0
    # 笔画宽度：墨像素到最近白像素距离的中值×2
    dist = cv2.distanceTransform(ink.astype(np.uint8), cv2.DIST_L2, 5)
    sw = float(np.median(dist[ink]) * 2) if ink.any() else 0.0
    frac = float(ink.mean())
    return len(txt), conf, cer(ref_text, txt), frac, sw


def main():
    pre = cv2.imread(os.path.join(HERE, 'diag_p58_preenh.png'))
    if pre is None:
        raise SystemExit('missing diag_p58_preenh.png')
    # 统一到 1600 宽（与用户给的 WPS/app 图同口径）
    scale = 1600.0 / pre.shape[1]
    pre = cv2.resize(pre, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    gray = enhance_gray(pre)
    cv2.imwrite(os.path.join(HERE, '_proto_gray.png'), gray)

    ref = ''.join(t for t, _, _ in ocr_lines(cv2.imread(os.path.join(HERE, 'wps.jpg'))))
    app_txt = ''.join(t for t, _, _ in ocr_lines(cv2.imread(os.path.join(HERE, 'app.jpg'))))
    print('ref chars=%d  app chars=%d  app CER=%.4f' % (len(ref), len(app_txt), cer(ref, app_txt)))

    variants = {}
    variants['current'] = closure(sauvola(gray, 0.34), sauvola(gray, 0.22))
    variants['strong_only'] = sauvola(gray, 0.34)
    for k in [0.26, 0.20, 0.15, 0.10]:
        variants['sauvola_%.2f' % k] = sauvola(gray, k)
    variants['otsu'] = gray < cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)[0]
    for c in [3, 5, 8, 12]:
        variants['adapt_c%d' % c] = gray < cv2.adaptiveThreshold(
            gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 51, c)

    print('%-16s %6s %6s %7s %7s %7s' % ('variant', 'chars', 'conf', 'CER', 'ink%', 'stroke'))
    for name, ink in variants.items():
        n, conf, cr, frac, sw = stats(ink, ref)
        print('%-16s %6d %6.3f %7.4f %7.2f %7.2f' % (name, n, conf, cr, frac * 100, sw))
        cv2.imwrite(os.path.join(HERE, '_bin_' + name + '.png'), to_img(ink))


if __name__ == '__main__':
    main()
