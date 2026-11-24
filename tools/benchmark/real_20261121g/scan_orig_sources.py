#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""离线四角展平所有 orig 拍摄图，测下半页弧度与表格特征，找漏网样本。

流程复刻 app: resize -> Canny -> 最大四边形 -> perspective warp -> 灰度。
不做 app 的曲率/斜率场（那正是要测的"原始弧度"）。
"""
import os, sys, glob
import cv2, numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, '..'))
sys.path.insert(0, HERE)
from glyph_curv_diag import glyph_curv
from find_clean_sample import table_features


def warp_quad(gray):
    h, w = gray.shape
    sc = 1200.0 / w
    im = cv2.resize(gray, None, fx=sc, fy=sc, interpolation=cv2.INTER_AREA)
    h, w = im.shape
    blur = cv2.GaussianBlur(im, (5, 5), 0)
    ed = cv2.Canny(blur, 40, 120)
    ed = cv2.morphologyEx(ed, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
    cnts, _ = cv2.findContours(ed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cnts = sorted(cnts, key=cv2.contourArea, reverse=True)[:12]
    H = W = 1200
    for c in cnts:
        per = cv2.arcLength(c, True)
        ap = cv2.approxPolyDP(c, 0.02 * per, True)
        if len(ap) != 4:
            continue
        area = abs(cv2.contourArea(ap))
        if area < 0.30 * w * h:
            continue
        pts = ap.reshape(4, 2).astype(np.float32)
        s = pts.sum(1); d = np.diff(pts, axis=1).ravel()
        tl = pts[np.argmin(s)]; br = pts[np.argmax(s)]
        tr = pts[np.argmin(d)]; bl = pts[np.argmax(d)]
        src = np.float32([tl, tr, br, bl])
        dst = np.float32([[0, 0], [W - 1, 0], [W - 1, H - 1], [0, H - 1]])
        return cv2.warpPerspective(im, cv2.getPerspectiveTransform(src, dst), (W, H))
    return None


def main():
    files = []
    for d in sorted(glob.glob(os.path.join(ROOT, 'real_*'))):
        files += sorted(glob.glob(os.path.join(d, 'orig*.jpg')))
        files += sorted(glob.glob(os.path.join(d, 'orig*.png')))
    print('%-46s %7s %6s %6s %6s %7s %7s %6s' %
          ('file', 'warp', 'lines', 'big%', 'bandhi', 'dn_c2', 'up_c2', 'dnrow'))
    for f in files:
        g = cv2.imread(f, 0)
        if g is None:
            continue
        wg = warp_quad(g)
        if wg is None:
            print('%-46s %7s' % (os.path.relpath(f, ROOT), 'FAIL'))
            continue
        nl, big, bh, nb = table_features(wg)
        sl = glyph_curv(wg)
        dn = [d['c2'] for d in sl if d['r'] > 0.6]
        up = [d['c2'] for d in sl if d['r'] < 0.5]
        m = lambda v: np.median(v) if v else float('nan')
        dc, uc = m(dn), m(up)
        clean = nl <= 2 and big < 0.06 and bh <= 1
        curved = (not np.isnan(dc)) and abs(dc) >= 5
        flag = ' <<< CANDIDATE' if clean and curved and len(dn) >= 3 else ''
        print('%-46s %7s %6d %6.3f %6d %+7.2f %+7.2f %6d%s' %
              (os.path.relpath(f, ROOT), 'OK', nl, big, bh, dc, uc, len(dn), flag))
        if flag:
            cv2.imwrite(os.path.join(HERE, 'cand_' + os.path.basename(f) + '.png'), wg)


if __name__ == '__main__':
    main()
