#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""测 dwgray 各行斜率 s(r)，判断线性 twist 是否够用；并对比用户app/WPS的下半页曲率。"""
import cv2, numpy as np, os, sys
from analyze2 import measure, stats

D = os.path.dirname(os.path.abspath(__file__))
G = cv2.imread(os.path.join(D, 'dump_p64_dwgray.png'), cv2.IMREAD_GRAYSCALE)


def slope_profile(gray):
    """复刻 lineSlopes：Otsu→行切带→顶端轮廓中值→稳健直线拟合。"""
    bw = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)[1]
    H, W = bw.shape
    proj = (bw > 0).sum(axis=1)
    thr = max(3.0, W * 0.003)
    out = []
    y = 0
    while y < H:
        if proj[y] <= thr:
            y += 1
            continue
        y0 = y
        while y < H and proj[y] > thr:
            y += 1
        bh = y - y0
        if bh < 8 or bh > H*0.10:
            continue
        sub = bw[y0:y, :] > 0
        anyink = sub.any(axis=0)
        if not anyink.any():
            continue
        top = np.full(W, -1, np.int32)
        top[anyink] = sub.argmax(axis=0)[anyink]
        xs = np.where(top >= 0)[0]
        if len(xs) == 0:
            continue
        x0, x1 = int(xs[0]), int(xs[-1])
        span = x1-x0
        if span < W*0.25:
            continue
        rad = max(2, span//60)
        px, pv = [], []
        for x in range(x0, x1+1):
            vv = top[max(x0,x-rad):min(x1+1,x+rad+1)]
            vv = vv[vv>=0]
            if len(vv)==0:
                continue
            px.append(float(x)); pv.append(float(np.median(vv)))
        if len(px)<40:
            continue
        px=np.array(px);pv=np.array(pv)
        # 两遍稳健拟合
        slope,icept=0.0,0.0;mad=1e9
        for pss in range(2):
            keep=[i for i in range(len(px)) if pss==0 or abs(pv[i]-(slope*px[i]+icept))<=3*mad]
            if len(keep)<40:break
            X=px[keep];Y=pv[keep]
            den=len(X)*(X*X).sum()-X.sum()**2
            if abs(den)<1e-9:break
            k=(len(X)*(X*Y).sum()-X.sum()*Y.sum())/den
            icept=(Y.sum()-k*X.sum())/len(X)
            if pss==0:
                res=np.sort(np.abs(pv[-(1)]-(k*px+icept)) if False else np.abs(pv-(k*px+icept)))
                mad=res[len(res)//2]*1.4826+1e-6
            slope=k
        out.append(((y0+y)/2.0, slope))
    return out


if __name__=='__main__':
    prof=slope_profile(G)
    print(f'dwgray 斜率样本 n={len(prof)}')
    H=G.shape[0]
    pts=[(y/H,k,np.degrees(np.arctan(k))) for y,k in prof]
    for r,k,deg in pts:
        print(f'  r={r:.3f} slope={k:+.5f} ({deg:+.2f}°)')
    if len(pts)>=6:
        r=np.array([p[0] for p in pts]);k=np.array([p[1] for p in pts])
        # 线性 vs 二次拟合残差
        l1=np.polyfit(r,k,1);l2=np.polyfit(r,k,2)
        e1=np.sqrt(np.mean((np.polyval(l1,r)-k)**2))
        e2=np.sqrt(np.mean((np.polyval(l2,r)-k)**2))
        print(f'线性拟合 s0={l1[1]:+.5f} s1={l1[0]:+.5f} 残差rms={e1:.5f}')
        print(f'二次拟合残差rms={e2:.5f}  改善={(1-e2/e1)*100:.1f}%')
