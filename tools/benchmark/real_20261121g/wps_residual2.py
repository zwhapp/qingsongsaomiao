#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""下半页真值口径：长水平线（表格框线/正文行带）Hough 角度，逐 gain 扫描。

用 jvmcheck --twist 产出的 Kotlin 真实场输出做基线，只对其再施加增量增益
(s0,s1)->(s0*g', s1*g') 时须注意：jvm_fp_after 已含 v80 场，若要全增益需
从 dwgray 重新施加。本脚本直接从 dwgray 施加 gain*s 场，口径干净。
"""
import cv2, numpy as np, os
D = os.path.dirname(os.path.abspath(__file__))
S0, S1 = 0.0754, -0.1789  # v80 baseline field (no gain)

def apply_linear(gray, s0, s1):
    h, w = gray.shape
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    r = yy / (h - 1.0)
    dy = np.clip((s0 + s1 * r) * (xx - w / 2.0), -h * 0.12, h * 0.12)
    mapy = np.clip(yy + dy, 0, h - 1).astype(np.float32)
    return cv2.remap(gray, xx, mapy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)

def line_angles(gray, ylo=0.5):
    """下半页所有长近水平线（框线+行带边缘）的稳健角度中位数与分布。"""
    h, w = gray.shape
    band = gray[int(h*ylo):h, :]
    edges = cv2.Canny(band.astype(np.float32), 50, 150)
    lines = cv2.HoughLinesP(edges, 1, np.pi/180.0, threshold=60,
                            minLineLength=int(w*0.20), maxLineGap=4)
    angs = []
    if lines is not None:
        for x1,y1,x2,y2 in lines.reshape(-1,4):
            dx=x2-x1; dy=y2-y1
            if abs(dx)<5 or abs(dy)>abs(dx)*0.5: continue
            angs.append(np.degrees(np.arctan2(float(dy),float(dx))))
    return np.array(angs)

def main():
    gray = cv2.imread(os.path.join(D,'fp_current_dwgray.png'), 0)
    # wps reference resized to dwgray size for visual panels
    wps = cv2.imread(os.path.join(D,'wps_work.png'), 0)
    h, w = gray.shape
    wpsr = cv2.resize(wps,(w,h),interpolation=cv2.INTER_AREA)
    print('dwgray %dx%d' % (w,h))
    for gain in [1.0, 1.3, 1.4, 1.5, 1.6]:
        out = apply_linear(gray, S0*gain, S1*gain)
        a = line_angles(out)
        med = np.median(a) if len(a) else float('nan')
        # upper-half control: same measurement on top half (should stay ~0)
        au = line_angles(out, ylo=0.0)  # full-page minus lower handled below
        al = a  # lower only
        # upper band angles: rows 0..0.5h
        h2=int(h*0.5); bandu=out[:h2,:]
        eu=cv2.Canny(bandu.astype(np.float32),50,150)
        lu=cv2.HoughLinesP(eu,1,np.pi/180.,threshold=60,minLineLength=int(w*0.20),maxLineGap=4)
        au_arr=[]
        if lu is not None:
            for x1,y1,x2,y2 in lu.reshape(-1,4):
                dx=x2-x1;dy=y2-y1
                if abs(dx)<5 or abs(dy)>abs(dx)*0.5: continue
                au_arr.append(np.degrees(np.arctan2(float(dy),float(dx))))
        umed=np.median(au_arr) if au_arr else float('nan')
        print('gain=%.1f lower-med=%+.3fdeg n=%d upper-med=%+.3fdeg n=%d' % (
            gain, med, len(al), umed, len(au_arr)))
    # WPS baseline for reference
    aw = line_angles(wpsr)
    print('WPS   lower-med=%+.3fdeg n=%d' % (np.median(aw) if len(aw) else float('nan'), len(aw)))

if __name__ == '__main__':
    main()
