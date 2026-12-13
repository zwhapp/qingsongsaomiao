# -*- coding: utf-8 -*-
"""Coons 展平后的两处收尾处理，离线标定参数（不改 app）。

缺陷 1：纸外硬白化按 mask 原始边界切，U2Net 偶尔少切纸缘 -> 贴边墨迹被白掉。
        改法：白化用 **膨胀后** 的 mask（内核 DILATE 像素）。
缺陷 2：顶/底/侧边的书脊暗带落在 mask 内，trimDarkEdges 判不出来 -> 黑带。
        改法：展平输出做"贴边暗带白化"：从四边向内扫描，连续暗行/暗列涂白，
               遇到连续 BRIGHT_BREAK 行正常即停，最多吃 MAX_FRAC 比例。

用法: py u2net_coons_polish.py incoming/batch_bent_book_01 [...]
输出: C:/tmp/<tag>_polish.jpg / _polish_s.jpg，并打印 OCR 对比。
"""
import sys
import os
import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)
from ocr_util import ocr_lines, normalize
from u2net_coons import coons_map

MASK_DIR = os.path.join(HERE, 'ml_dewarp_evidence', 'masks')

DILATE = 9          # mask 膨胀像素（4000px 输入尺度按需缩放）
DARK_T = 150        # 暗像素阈值（0~255）
DARK_FRAC = 0.55    # 一行/列里暗像素占比超过即判为暗带
BRIGHT_BREAK = 3    # 连续 N 行不暗即停止（防吃正文）
MAX_FRAC = 0.06     # 单边最多吃掉的画幅比例


def dilate_mask(mask_bool, px):
    if px <= 0:
        return mask_bool
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (px * 2 + 1, px * 2 + 1))
    return cv2.dilate(mask_bool.astype(np.uint8), k).astype(bool)


def _scan(mat, axis, reverse, max_px):
    """沿 axis 从一侧扫暗带长度。mat: 2D bool dark。返回该侧暗带像素数。"""
    n = mat.shape[0] if axis == 0 else mat.shape[1]
    limit = min(n, max_px)
    run = 0
    best = 0
    idx = range(limit)
    if reverse:
        idx = range(1, limit + 1)
    for i in idx:
        pos = (n - 1 - (i - 1)) if reverse else (i - 1)
        row = mat[pos, :] if axis == 0 else mat[:, pos]
        frac = row.mean() if row.size else 0.0
        if frac >= DARK_FRAC:
            run += 1
            if run > best:
                best = run
            if best >= MAX_FRAC * n:
                break
        else:
            if run > 0:
                run = 0
                # 已经越过暗带；若紧接的正常行不足 BRIGHT_BREAK 仍算暗带内
                if best > 0:
                    break
    return best


def whiten_border_dark(img, dilate_px=DILATE):
    """把贴边暗带涂白。img: BGR uint8。返回 (out, 各边吃掉像素数)。"""
    h, w = img.shape[:2]
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    dark = gray < DARK_T
    max_px = int(min(h, w) * MAX_FRAC)
    info = {}
    # 逐边扫描（用不带边框的副本）
    t = _scan(dark, 0, False, max_px)
    b = _scan(dark, 0, True, max_px)
    l = _scan(dark.T, 0, False, max_px)
    r = _scan(dark.T, 0, True, max_px)
    info = dict(top=t, bottom=b, left=l, right=r)
    out = img.copy()
    if t:
        out[:t, :] = 255
    if b:
        out[h - b:, :] = 255
    if l:
        out[:, :l] = 255
    if r:
        out[:, w - r:] = 255
    return out, info


def polish(orig, mask_bool, dilate_px=DILATE, border=True):
    h, w = orig.shape[:2]
    scale = min(h, w) / 4000.0
    px = max(0, int(round(dilate_px * max(scale, 0.5))))
    mapx, mapy = coons_map((mask_bool.astype(np.uint8)) * 255)
    flat = cv2.remap(orig, mapx, mapy, cv2.INTER_LINEAR,
                     borderMode=cv2.BORDER_CONSTANT, borderValue=(255, 255, 255))
    m8 = (dilate_mask(mask_bool, px).astype(np.uint8)) * 255
    mw = cv2.remap(m8, mapx, mapy, cv2.INTER_LINEAR,
                   borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    out = flat.copy()
    out[mw <= 127] = 255
    info = {}
    if border:
        out, info = whiten_border_dark(out, px)
    return out, info


def main():
    for d in sys.argv[1:]:
        tag = os.path.basename(d.rstrip('/\\'))
        orig = cv2.imread(os.path.join(d, 'orig.jpg'))
        mp = os.path.join(MASK_DIR, '%s_mask.png' % tag)
        if orig is None or not os.path.exists(mp):
            print('skip', d)
            continue
        mask = cv2.imread(mp, cv2.IMREAD_GRAYSCALE) > 0

        base, _ = polish(orig, mask, dilate_px=0, border=False)   # 现状
        new, info = polish(orig, mask, DILATE, border=True)       # 改进

        cb = len(normalize(''.join(t for t, _, _ in ocr_lines(base))))
        cn = len(normalize(''.join(t for t, _, _ in ocr_lines(new))))
        wps = cv2.imread(os.path.join(d, 'wps.jpg'))
        cw = len(normalize(''.join(t for t, _, _ in ocr_lines(wps)))) if wps is not None else -1
        cv2.imwrite('C:/tmp/%s_polish.jpg' % tag, new)
        s = 900 / new.shape[0]
        cv2.imwrite('C:/tmp/%s_polish_s.jpg' % tag, cv2.resize(new, None, fx=s, fy=s))
        print('%-20s 现状=%d  改进=%d  WPS=%d  | 暗带 %s' % (tag, cb, cn, cw, info))


if __name__ == '__main__':
    main()
