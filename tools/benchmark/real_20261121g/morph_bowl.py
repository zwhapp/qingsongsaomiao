#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""可靠方法：形态学连接字符成行带 -> 每行带测中/左/右 y -> 碗状+斜率场。
在灰度 warped 图上做（笔画清晰），验证后再移植 Kotlin。"""
import cv2, numpy as np, os
D=os.path.dirname(os.path.abspath(__file__))
im0=cv2.imread(os.path.join(D,'dump_p64_warped_before_rc.png'),cv2.IMREAD_GRAYSCALE)
Hh=1400
im0=cv2.resize(im0,(int(im0.shape[1]*Hh/im0.shape[0]),Hh),interpolation=cv2.INTER_AREA)
h,w=im0.shape

def get_bands(im):
    cl=cv2.createCLAHE(clipLimit=4.0,tileGridSize=(12,12)).apply(im)
    _,bw=cv2.threshold(cl,0,255,cv2.THRESH_BINARY_INV+cv2.THRESH_OTSU)
    # 大水平核连接同行字符
    hh=cv2.getStructuringElement(cv2.MORPH_RECT,(max(15,w//40),1))
    r=cv2.morphologyEx(bw,cv2.MORPH_CLOSE,hh)
    r=cv2.morphologyEx(r,cv2.MORPH_CLOSE,cv2.getStructuringElement(cv2.MORPH_RECT,(1,3)))
    n,lab,stats,cent=cv2.connectedComponentsWithStats(r,8)
    bands=[]
    for i in range(1,n):
        x,y,ww,wh,area=stats[i]
        if ww>w*0.3 and 6<=wh<=55 and area>300:
            bands.append((y,y+wh,x,x+ww))
    return sorted(bands)

def measure_band(im,band):
    y0,y1,x0,x1=band
    # 在该行带内，逐列找墨迹的垂直中心（用形态学结果更稳）
    cl=cv2.createCLAHE(clipLimit=4.0,tileGridSize=(12,12)).apply(im)
    _,bw=cv2.threshold(cl,0,255,cv2.THRESH_BINARY_INV+cv2.THRESH_OTSU)
    yy0=max(0,y0-6); yy1=min(h,y1+6)
    sub=bw[yy0:yy1,:]
    mass=sub.sum(0)
    cols=np.where(mass>0)[0]
    cols=cols[(cols>=x0)&(cols<=x1)]
    if len(cols)<30: return None
    ys=np.arange(yy0,yy1,dtype=float)
    cen=(sub[:,cols]*ys[:,None]).sum(0)/np.maximum(mass[cols],1e-6)
    xx=cols.astype(float)
    # 三段中位
    lo,hi=xx.min(),xx.max()
    l=(xx<lo+0.25*(hi-lo)); r=(xx>lo+0.75*(hi-lo)); m=(~l)&(~r)
    if l.sum()<5 or r.sum()<5 or m.sum()<5: return None
    yl,yr,ym=np.median(cen[l]),np.median(cen[r]),np.median(cen[m])
    xl,xr=np.median(xx[l]),np.median(xx[r])
    return (yl,ym,yr,xl,xr,(y0+y1)/2.0)

bands=get_bands(im0)
print('bands',len(bands))
rows=[]
for b in bands:
    v=measure_band(im0,b)
    if v: rows.append(v)
print('measured rows',len(rows))
print('\n  ymid    左y    中y    右y   斜率(右-左)  碗状(中-两端均值)')
for yl,ym,yr,xl,xr,yc in rows:
    bowl=ym-(yl+yr)/2
    print('%5.0f  %5.0f  %5.0f  %5.0f    %+7.2f       %+7.2f'%(yc,yl,ym,yr,yr-yl,bowl))
