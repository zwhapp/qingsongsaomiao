#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""决定性验证：滑动窗口测每行倾斜+碗状（不依赖分行），生成 dy 场并肉眼验证。"""
import cv2
import numpy as np
import os
import sys

D = os.path.dirname(os.path.abspath(__file__))
H = 1400
WH = 30          # 滑窗高度（约1-2行）
STEP = 10


def load(path):
    im = cv2.imread(os.path.join(D, path), cv2.IMREAD_GRAYSCALE)
    ow, oh = im.shape[1], im.shape[0]
    small = cv2.resize(im, (int(ow*H/oh), H), interpolation=cv2.INTER_AREA)
    return small, im, ow, oh


def measure_windows(im):
    ink = (im < 150).astype(np.float32)
    h, w = im.shape
    xL, xM, xR = (0.10,0.30), (0.40,0.60), (0.70,0.90)
    rows = []
    for y0 in range(int(0.28*h), h-WH, STEP):
        strip = ink[y0:y0+WH, :]
        mass = strip.sum(axis=0)
        if mass.max() < 3:
            continue
        idx = np.arange(y0, y0+WH, dtype=float)
        cen = (strip * idx[:,None]).sum(axis=0) / np.maximum(mass, 1e-6)
        def bandc(lo, hi):
            m = (np.arange(w)/w >= lo) & (np.arange(w)/w < hi) & (mass > 2)
            return np.median(cen[m]) if m.sum() >= 8 else np.nan
        yl, ym, yr = bandc(*xL), bandc(*xM), bandc(*xR)
        if any(np.isnan(v) for v in (yl,ym,yr)):
            continue
        slope = (yr - yl) / 0.6          # px per unit-x
        bowl = ym - (yl+yr)/2.0          # 正=中段下凹
        rows.append((y0+WH/2.0, slope, bowl))
    return np.array(sorted(rows))


def build_field(h, w, rows):
    ys = rows[:,0]
    sl = rows[:,1]
    bw = rows[:,2]
    # 轻平滑
    k=5
    sl = np.convolve(sl, np.ones(k)/k, mode='same')
    bw = np.convolve(bw, np.ones(k)/k, mode='same')
    # 上半页强制无畸变（y<0.28h 用第一行值衰减到0）
    y_top = ys.max()
    dy = np.zeros((h,w), np.float32)
    xs = np.arange(w)/w
    u = (xs-0.5)/0.4
    cap = h*0.03
    for y in range(h):
        if y < ys.min():
            continue
        s = np.interp(y, ys, sl)
        b = np.interp(y, ys, bw)
        shift = -(s*(xs-0.5) + b*(1-u*u))
        dy[y,:] = np.clip(shift, -cap, cap)
    return dy, ys, sl, bw


def main():
    src = sys.argv[1] if len(sys.argv)>1 else 'user_new_v79.jpg'
    dst = sys.argv[2] if len(sys.argv)>2 else 'flat_v2.png'
    small, orig, ow, oh = load(src)
    rows = measure_windows(small)
    print('windows', len(rows))
    print('  y     斜率slope   碗状bowl')
    for r in rows[::3]:
        print('  %.0f   %+7.2f   %+7.2f'%(r[0],r[1],r[2]))
    h,w = small.shape
    dy, ys, sl, bw = build_field(h,w,rows)
    mapx = np.tile(np.arange(w,dtype=np.float32),(h,1))
    mapy = np.arange(h,dtype=np.float32)[:,None]+dy
    mapy = np.clip(mapy,0,h-1).astype(np.float32)
    flat = cv2.remap(small,mapx,mapy,cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE)
    flat = cv2.resize(flat,(ow,oh),interpolation=cv2.INTER_CUBIC)
    cv2.imwrite(os.path.join(D,dst),flat)
    # 下半页并排
    y0,y1=int(oh*0.5),int(oh*0.96)
    a=orig[y0:y1,:]; b=flat[y0:y1,:]
    W=780
    rs=lambda x: cv2.resize(x,(W,int(x.shape[0]*W/x.shape[1])),interpolation=cv2.INTER_AREA)
    a,b=rs(a),rs(b)
    Hh=max(a.shape[0],b.shape[0])
    pad=lambda x: np.vstack([x,np.full((Hh-x.shape[0],x.shape[1]),255,np.uint8)])
    sep=np.full((Hh,12),128,np.uint8)
    cv2.imwrite(os.path.join(D,'flat_v2_compare_bottom.png'),np.hstack([pad(a),sep,pad(b)]))
    print('saved',dst)

if __name__=='__main__':
    main()
