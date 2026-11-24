#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""用 WPS 展平参考图判断页面内容：找出下半页纯正文(无表格/无图)的样本。

WPS 图已展平，无透视/弯曲干扰，测表格框线最可靠。
输出：目录 / 下半页长水平线数 / 大块占比 / 行带数 / 候选标记。
"""
import os, glob
import cv2, numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))


def features(gray):
    h, w = gray.shape
    band = gray[int(h * 0.55):h, :]
    ed = cv2.Canny(band, 40, 120)
    ls = cv2.HoughLinesP(ed, 1, np.pi / 180, threshold=50,
                         minLineLength=int(w * 0.22), maxLineGap=6)
    n = 0
    if ls is not None:
        for x1, y1, x2, y2 in ls.reshape(-1, 4):
            dx, dy = x2 - x1, y2 - y1
            if abs(dx) < 5 or abs(dy) > abs(dx) * 0.15:
                continue
            n += 1
    bw = cv2.threshold(band, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)[1]
    nn, lab, stats, cents = cv2.connectedComponentsWithStats(bw, 8)
    areas = stats[1:, cv2.CC_STAT_AREA]
    big = float(areas.max()) / (band.shape[0] * band.shape[1]) if len(areas) else 0
    # 行带高度一致性：正文行带高度相近，表格块会产生超高带
    rowink = bw.sum(1)
    thr = max(rowink.mean() * 0.5, 1.0)
    rows = np.where(rowink > thr)[0]
    bands = []
    if len(rows):
        s = p = rows[0]
        for r in rows[1:]:
            if r - p <= 2:
                p = r
            else:
                bands.append((s, p)); s = p = r
        bands.append((s, p))
    hs = [b1 - b0 for b0, b1 in bands]
    hi = sum(1 for x in hs if x > 26)
    return n, big, len(bands), hi, (np.median(hs) if hs else 0)


def main():
    print('%-42s %6s %6s %6s %6s %6s  %s' %
          ('wps file', 'lines', 'big%', 'bands', 'hi', 'medH', 'flag'))
    for d in sorted(glob.glob(os.path.join(ROOT, 'real_*'))):
        for wf in sorted(glob.glob(os.path.join(d, 'wps*.jpg')) +
                         glob.glob(os.path.join(d, 'wps*.png'))):
            g = cv2.imread(wf, 0)
            if g is None or g.shape[1] < 600:
                continue
            n, big, nb, hi, mh = features(g)
            # 纯正文：无长水平线、无大粘连块、无超高行带
            flag = 'TEXT-ONLY' if n <= 2 and big < 0.06 and hi <= 1 else ''
            print('%-42s %6d %6.3f %6d %6d %6.0f  %s' %
                  (os.path.relpath(wf, ROOT), n, big, nb, hi, mh, flag))
            if flag:
                orig = os.path.join(d, 'orig.jpg')
                print('    -> orig: %s' % ('YES' if os.path.exists(orig) else 'no'))


if __name__ == '__main__':
    main()
