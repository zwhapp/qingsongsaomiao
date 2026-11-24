# -*- coding: utf-8 -*-
"""p59 清晰页快速通道离线原型：复刻 ScanEnhancer.binarizeBlackWhite 并做参数扫描。

输入：p59_p59_preenh.png（模拟器转储的增强前全分辨率彩色图）
真值：p59 原图 OCR（同一页）；WPS 细宋体观感以 p59_fastpath_cmp.png 顶栏为参照。
"""
import os
import sys
import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
BENCH = os.path.normpath(os.path.join(HERE, ".."))
sys.path.insert(0, BENCH)
from ocr_util import ocr_lines, cer, normalize  # noqa: E402

K_STRONG = 0.34
K_WEAK = 0.22
R = 128.0
MIN_AREA = 4


def suppress_glare(bgr):
    """复刻 ScanEnhancer.suppressGlareCore 的工作分辨率掩膜/增益计算。"""
    h, w = bgr.shape[:2]
    scale = min(1.0, 416.0 / max(w, h))
    work_w = max(30, int(w * scale))
    work_h = max(30, int(h * scale))
    work = cv2.resize(bgr, (work_w, work_h), interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(work, cv2.COLOR_BGR2GRAY)
    local_min = cv2.erode(gray, np.ones((15, 15), np.uint8))
    cand = np.where(local_min > 110, 255, 0).astype(np.uint8)
    mask = cv2.morphologyEx(cand, cv2.MORPH_CLOSE,
                            cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15)))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN,
                            cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2, 2)))
    frac = float((mask > 0).mean())
    if frac < 0.003:
        return bgr, dict(frac=frac, skip='low_frac')
    hist = np.bincount(gray[mask > 0].ravel(), minlength=256)
    cdf = np.cumsum(hist)
    lo = float(np.searchsorted(cdf, 0.05 * cdf[-1]))
    hi = float(np.searchsorted(cdf, 0.95 * cdf[-1]))
    rng = hi - lo
    if rng < 13:
        return bgr, dict(frac=frac, skip='information_lost', lo=lo, hi=hi)
    ink_cut = lo + (110.0 - 40.0) * rng / (255.0 - 40.0)
    ink_frac = float(hist[:int(ink_cut) + 1].sum() / max(1, (mask > 0).sum()))
    if ink_frac > 0.30:
        return bgr, dict(frac=frac, skip='noise_explosion', lo=lo, hi=hi)
    feather = cv2.GaussianBlur(mask, (0, 0), 7.0).astype(np.float32) / 255.0
    remap = np.clip((gray.astype(np.float32) - lo) * (255.0 - 40.0) / rng + 40.0, 0, 255)
    denom = np.maximum(gray.astype(np.float32), 1.0)
    gain = (remap / denom - 1.0) * feather + 1.0
    gain_full = cv2.resize(gain, (w, h), interpolation=cv2.INTER_LINEAR)
    out = np.clip(np.rint(bgr.astype(np.float32) * gain_full[:, :, None]), 0, 255).astype(np.uint8)
    return out, dict(frac=frac, lo=lo, hi=hi, ink_frac=ink_frac)


def box_mean_std(f, win):
    mean = cv2.boxFilter(f, cv2.CV_32F, (win, win))
    mean_sq = cv2.boxFilter(f * f, cv2.CV_32F, (win, win))
    std = np.sqrt(np.maximum(mean_sq - mean * mean, 0.0))
    return mean, std


def sauvola(gray, k, win=None):
    f = gray.astype(np.float32)
    if win is None:
        win = max(15, min(201, max(f.shape) // 65))
        if win % 2 == 0:
            win += 1
    mean, std = box_mean_std(f, win)
    return f < (mean * (1.0 - k) + mean * std * k / R)


def closure(strong, weak, max_iter=64):
    ker = np.ones((3, 3), np.uint8)
    seed = strong.astype(np.uint8)
    prev = -1
    for _ in range(max_iter):
        grown = cv2.dilate(seed, ker) & (weak.astype(np.uint8))
        cnt = int(grown.sum())
        seed = grown
        if cnt == prev:
            break
        prev = cnt
    return seed.astype(bool)


def remove_small(mask, min_area=MIN_AREA):
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), 8)
    if n <= 1:
        return mask
    small = stats[1:, cv2.CC_STAT_AREA] < min_area
    drop = np.zeros(n, bool)
    drop[1:] = small
    return mask & ~drop[labels]


def estimate_stroke_w(ink):
    h, w = ink.shape
    f = 800.0 / max(h, w) if max(h, w) > 800 else 1.0
    if f < 1.0:
        small = cv2.resize(ink.astype(np.uint8) * 255, None, fx=f, fy=f,
                           interpolation=cv2.INTER_AREA)
        small = small > 127
    else:
        small = ink
    if not small.any():
        return 10.0
    dist = cv2.distanceTransform(small.astype(np.uint8), cv2.DIST_L2, 3)
    return float(dist[small].mean() * 4.0)


def remove_border_bands(img):
    """复刻 Kotlin removeBorderBands 的贴边横/竖黑带判据（纸 255 / 墨 0）。"""
    h, w = img.shape
    ink = img < 128
    n, labels, stats, _ = cv2.connectedComponentsWithStats(ink.astype(np.uint8), 8)
    if n <= 1:
        return img
    heights = []
    for i in range(1, n):
        x, y, cw, ch, area = stats[i]
        if area >= 60 and h * 0.004 <= ch <= h * 0.08:
            heights.append(ch)
    med_h = float(np.median(heights)) if len(heights) >= 12 else 0.0
    out = img.copy()
    for i in range(1, n):
        x, y, cw, ch, area = stats[i]
        touches = x == 0 or y == 0 or x + cw >= w or y + ch >= h
        fill = area / (cw * ch) if cw > 0 and ch > 0 else 1.0
        band = (cw >= 0.95 * w and ch >= 0.01 * h) or (ch >= 0.95 * h and cw >= 0.01 * w)
        if touches and band and area >= 0.005 * h * w:
            out[labels == i] = 255
            continue
        large = med_h >= 30
        min_blob_h = 0.5 * med_h if large else med_h
        min_area = h * w * (0.00012 if large else 0.0002)
        bottom = (med_h > 0 and y >= 0.85 * h and
                  max(cw, ch) >= 1.5 * med_h and ch >= min_blob_h and
                  fill <= 0.60 and area >= min_area)
        if bottom:
            out[labels == i] = 255
    return out


def binarize(gray, k_weak=K_WEAK, k_strong=K_STRONG, win=None,
             do_moire=True, do_bridge=True, do_bands=True):
    strong = sauvola(gray, k_strong, win)
    weak = sauvola(gray, k_weak, win)
    ink = closure(strong, weak)
    out = np.where(ink, 0, 255).astype(np.uint8)

    ink2 = out < 128
    ink2 = remove_small(ink2)
    out = np.where(ink2, 0, 255).astype(np.uint8)
    stroke_w = estimate_stroke_w(ink2)

    if do_moire:
        res_k = min(6, max(3, max(out.shape) // 1000))
        moire_k = min(res_k, max(1, int(stroke_w - 1.0)))
        if moire_k >= 3:
            kern = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (moire_k, moire_k))
            out = cv2.morphologyEx(out, cv2.MORPH_OPEN, kern)
            out = cv2.morphologyEx(out, cv2.MORPH_CLOSE, kern)

    if do_bands:
        out = remove_border_bands(out)

    if do_bridge:
        ink3 = out < 128
        kern3 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        ink3 = cv2.morphologyEx(ink3.astype(np.uint8), cv2.MORPH_CLOSE, kern3).astype(bool)
        ink3 = remove_small(ink3)
        out = np.where(ink3, 0, 255).astype(np.uint8)
    return out, stroke_w


def metrics(img, ref):
    txt = ''.join(t for t, _, _ in ocr_lines(img))
    ink = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) < 128 if img.ndim == 3 else img < 128
    dist = cv2.distanceTransform(ink.astype(np.uint8), cv2.DIST_L2, 5)
    sw = float(np.median(dist[ink]) * 2) if ink.any() else 0.0
    return len(normalize(txt)), cer(ref, txt), float(ink.mean()) * 100.0, sw


def main():
    pre = cv2.imread(os.path.join(HERE, 'p59_p59_preenh.png'))
    if pre is None:
        raise SystemExit('missing p59_p59_preenh.png')
    glared, ginfo = suppress_glare(pre)
    print('glare:', ginfo)
    cv2.imwrite(os.path.join(HERE, '_p59_glared.png'), glared)
    gray = cv2.cvtColor(glared, cv2.COLOR_BGR2GRAY)
    photo = cv2.imread(os.path.join(HERE, '..', '..', '..', 'app', 'src', 'debug',
                                    'assets', 'scanin', 'p59.jpg'))
    ref = ''.join(t for t, _, _ in ocr_lines(photo))
    print('ref chars=%d' % len(normalize(ref)))

    fp = cv2.imread(os.path.join(HERE, 'fp_p59_p59_out.png'), cv2.IMREAD_GRAYSCALE)
    k8 = cv2.imread(os.path.join(HERE, 'k8_p59_p59_out.png'), cv2.IMREAD_GRAYSCALE)
    print('%-26s %6s %6s %7s %7s %8s' % ('variant', 'chars', 'CER', 'ink%', 'sw', 'diff_fp%'))
    variants = {
        'current_k0.08': dict(k_weak=0.08),
        'k0.05': dict(k_weak=0.05),
        'k0.11': dict(k_weak=0.11),
        'k0.14': dict(k_weak=0.14),
        'k0.18': dict(k_weak=0.18),
        'k0.08_nomorph': dict(k_weak=0.08, do_moire=False, do_bridge=False),
        'k0.11_nomorph': dict(k_weak=0.11, do_moire=False, do_bridge=False),
        'k0.14_nomorph': dict(k_weak=0.14, do_moire=False, do_bridge=False),
        'k0.18_nomorph': dict(k_weak=0.18, do_moire=False, do_bridge=False),
        'k0.11_win41': dict(k_weak=0.11, win=41),
        'k0.11_win31': dict(k_weak=0.11, win=31),
        'k0.14_win41': dict(k_weak=0.14, win=41),
    }
    for name, kw in variants.items():
        out, sw = binarize(gray, **kw)
        cv2.imwrite(os.path.join(HERE, '_sharp_%s.png' % name), out)
        bgr = cv2.cvtColor(out, cv2.COLOR_GRAY2BGR)
        n, cr, frac, swm = metrics(bgr, ref)
        diff_fp = float(np.mean(out != fp)) * 100 if fp is not None and out.shape == fp.shape else -1
        print('%-26s %6d %6.4f %7.2f %7.2f %8.2f' %
              (name, n, cr, frac, swm, diff_fp))
    if fp is not None and k8 is not None:
        print('fp ink%%=%.2f  k8 ink%%=%.2f  fp-vs-k8 diff%%=%.2f' %
              (float((fp < 128).mean()) * 100, float((k8 < 128).mean()) * 100,
               float(np.mean(fp != k8)) * 100))


if __name__ == '__main__':
    main()
