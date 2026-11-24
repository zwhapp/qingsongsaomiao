#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""用 SIFT 把 orig 配准到已展平的 WPS 图，测残留弧度找纯正文有弧度样本。

原理：单应只纠正透视，不纠正局部弯曲（曲线经单应仍是曲线）。
所以配准后字行残留的弯曲 = app 需要修的真实弧度。
WPS 图同时提供"内容是否纯正文"与"展平真值"两重信息。
"""
import os, sys, glob
import cv2, numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, '..'))
sys.path.insert(0, HERE)
from glyph_curv_diag import glyph_curv
from find_clean_sample import table_features


def align(orig, wps):
    """把 orig 配准到 wps 坐标系。返回 wps 尺寸下的 orig 灰度。"""
    H = 900
    def rs(im):
        s = H / float(im.shape[0])
        return cv2.resize(im, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    a, b = rs(orig), rs(wps)
    sift = cv2.SIFT_create(nfeatures=3000)
    ka, da = sift.detectAndCompute(a, None)
    kb, db = sift.detectAndCompute(b, None)
    if da is None or db is None or len(ka) < 20 or len(kb) < 20:
        return None, 0
    matches = cv2.BFMatcher().knnMatch(da, db, k=2)
    good = [m for m, n in matches if m.distance < 0.7 * n.distance]
    if len(good) < 20:
        return None, len(good)
    sa = np.float32([ka[m.queryIdx].pt for m in good])
    sb = np.float32([kb[m.trainIdx].pt for m in good])
    M, mask = cv2.findHomography(sa, sb, cv2.RANSAC, 4.0)
    if M is None:
        return None, len(good)
    inl = int(mask.sum())
    if inl < 15:
        return None, inl
    # 用 inlier 重估，提高精度
    goodin = [g for g, k in zip(good, mask.ravel()) if k]
    sa = np.float32([ka[m.queryIdx].pt for m in goodin])
    sb = np.float32([kb[m.trainIdx].pt for m in goodin])
    M, _ = cv2.findHomography(sa, sb, cv2.RANSAC, 3.0)
    return cv2.warpPerspective(a, M, (b.shape[1], b.shape[0]),
                               borderMode=cv2.BORDER_REPLICATE), inl


def main():
    print('%-30s %6s %6s %6s %8s %8s %6s  %s' %
          ('dir', 'inl', 'lines', 'big%', 'dn_c2', 'up_c2', 'dnrow', 'flag'))
    for d in sorted(glob.glob(os.path.join(ROOT, 'real_*'))):
        op = os.path.join(d, 'orig.jpg')
        wp = os.path.join(d, 'wps.jpg')
        if not (os.path.exists(op) and os.path.exists(wp)):
            continue
        orig, wps = cv2.imread(op, 0), cv2.imread(wp, 0)
        al, inl = align(orig, wps)
        if al is None:
            print('%-30s %6d  ALIGN FAIL' % (os.path.basename(d), inl))
            continue
        nl, big, bh, nb = table_features(al)
        # wps 尺寸裁到内容（去白边后再测行）
        sl = glyph_curv(al)
        dn = [x['c2'] for x in sl if x['r'] > 0.6]
        up = [x['c2'] for x in sl if x['r'] < 0.5]
        m = lambda v: np.median(v) if v else float('nan')
        dc, uc = m(dn), m(up)
        clean = nl <= 2 and big < 0.06 and bh <= 1
        curved = (not np.isnan(dc)) and abs(dc) >= 4
        flag = ' <<< CANDIDATE' if clean and curved and len(dn) >= 3 else ''
        print('%-30s %6d %6d %6.3f %+8.2f %+8.2f %6d%s' %
              (os.path.basename(d), inl, nl, big, dc, uc, len(dn), flag))
        if flag:
            cv2.imwrite(os.path.join(HERE, 'align_' + os.path.basename(d) + '.png'), al)


if __name__ == '__main__':
    main()
