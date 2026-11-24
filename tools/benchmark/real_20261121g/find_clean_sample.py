#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""扫描所有 benchmark dwgray，找出"下半页纯正文(无表格) + 有可见弧度"的样本。

打分口径：
  table_lines : 下半页 Hough 长水平线数量（表格框线特征）
  bigblock    : 下半页最大连通域面积占下半页比例（表格块粘连特征）
  band_hi     : 行带高度 > 26px 的带数（表格块被当单行特征）
  dn_c2       : 下半页单字行二次弧度中位数（|c2| 大 = 有弧可修）
  dn_rows     : 下半页单字行数（太少的不可靠）
候选条件：table_lines<=2, bigblock<0.06, dn_rows>=3, |dn_c2|>=5
"""
import os, sys, glob
import cv2, numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, '..'))
sys.path.insert(0, HERE)
from glyph_curv_diag import glyph_curv


def table_features(gray):
    h, w = gray.shape
    lo = int(h * 0.55)
    band = gray[lo:h, :]
    # 长水平线
    ed = cv2.Canny(band, 40, 120)
    ls = cv2.HoughLinesP(ed, 1, np.pi / 180, threshold=45,
                         minLineLength=int(w * 0.22), maxLineGap=6)
    nlines = 0
    if ls is not None:
        for x1, y1, x2, y2 in ls.reshape(-1, 4):
            dx, dy = x2 - x1, y2 - y1
            if abs(dx) < 5 or abs(dy) > abs(dx) * 0.20:
                continue
            nlines += 1
    # 大连通域（表格外框会形成超大组件）
    bw = cv2.threshold(band, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)[1]
    n, lab, stats, cents = cv2.connectedComponentsWithStats(bw, 8)
    areas = stats[1:, cv2.CC_STAT_AREA]
    big = float(areas.max()) / float(band.shape[0] * band.shape[1]) if len(areas) else 0.0
    # 行带高度
    rowink = bw.sum(1)
    thr = max(rowink.mean() * 0.5, 1.0) if rowink.mean() > 0 else 1.0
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
    band_hi = sum(1 for (b0, b1) in bands if b1 - b0 > 26)
    return nlines, big, band_hi, len(bands)


def main():
    files = []
    for d in sorted(glob.glob(os.path.join(ROOT, 'real_*'))):
        files += sorted(glob.glob(os.path.join(d, '*dwgray*.png')))
    print('%-52s %6s %6s %6s %6s %7s %7s %6s %s' %
          ('file', 'lines', 'big%', 'bandhi', 'bands', 'dn_c2', 'up_c2', 'dnrow', 'flag'))
    cands = []
    for f in files:
        g = cv2.imread(f, 0)
        if g is None:
            continue
        nl, big, bh, nb = table_features(g)
        sl = glyph_curv(g)
        dn = [d['c2'] for d in sl if d['r'] > 0.6]
        up = [d['c2'] for d in sl if d['r'] < 0.5]
        m = lambda v: np.median(v) if v else float('nan')
        dc, uc = m(dn), m(up)
        clean = nl <= 2 and big < 0.06 and bh <= 1
        curved = (not np.isnan(dc)) and abs(dc) >= 5
        enough = len(dn) >= 3
        flag = ('CANDIDATE' if clean and curved and enough else
                ('clean' if clean and enough else
                 ('curved-table' if curved else '')))
        rel = os.path.relpath(f, ROOT)
        print('%-52s %6d %6.3f %6d %6d %+7.2f %+7.2f %6d %s' %
              (rel, nl, big, bh, nb, dc, uc, len(dn), flag))
        if flag == 'CANDIDATE':
            cands.append((rel, dc, nl, big, bh, len(dn)))
    print('\nCANDIDATES: %d' % len(cands))
    for c in cands:
        print('  %s dn_c2=%+.2f lines=%d big=%.3f bandhi=%d dnrows=%d' % c)


if __name__ == '__main__':
    main()
