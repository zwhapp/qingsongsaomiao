#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""关键诊断：
(1) 用户新图 vs 旧版app输出，配准后像素差 —— 判断用户版本是否真的变了
(2) wps→app 稠密光流场 —— 求真值形变的方向/形态
"""
import cv2
import numpy as np
import os

D = os.path.dirname(os.path.abspath(__file__))
def rd(n): return cv2.imread(os.path.join(D,n), cv2.IMREAD_GRAYSCALE)

old = rd('app.jpg')       # 旧版输出
new = rd('user_new_v79.jpg')  # 用户新图
wps = rd('wps.jpg')

# 统一高度
Hh=1200
rs=lambda im: cv2.resize(im,(int(im.shape[1]*Hh/im.shape[0]),Hh),interpolation=cv2.INTER_AREA)
O,N,W = rs(old),rs(new),rs(wps)
# 宽度对齐
ww=min(O.shape[1],N.shape[1],W.shape[1])
O,N,W=O[:,:ww],N[:,:ww],W[:,:ww]

print('=== (1) 新图 vs 旧版 ===')
# ECC 配准（仿射）
def ecc_align(ref, mov):
    warp=np.eye(2,3,dtype=np.float32)
    try:
        cv2.findTransformECC(ref, mov, warp, cv2.MOTION_AFFINE,
            (cv2.TERM_CRITERIA_EPS|cv2.TERM_CRITERIA_COUNT,200,1e-5),None,5)
        aligned=cv2.warpAffine(mov,warp,(ref.shape[1],ref.shape[0]),
            flags=cv2.INTER_LINEAR+cv2.WARP_INVERSE_MAP)
        return aligned,warp
    except Exception as e:
        return mov,warp
Nal,warp=ecc_align(O,N)
d=cv2.absdiff(O,Nal)
print('old vs new(aligned): mean|diff|=%.2f  changed(>60)=%.2f%%'%(d.mean(),100*cv2.countNonZero(d>60)/d.size))
cv2.imwrite(os.path.join(D,'diag_old_vs_new.png'),np.hstack([O,Nal,d]))

print('\n=== (2) wps→app 光流(真值形变) ===')
# 用 DIS 光流：从 wps 流到 app（即 app 需要怎么变形才能对齐 wps 的反向）
dis=cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
Wf=W.astype(np.uint8); Nf=N.astype(np.uint8)
flow=dis.calc(Wf,Nf,None)   # flow: 对每个wps点, 指向app的位移
fy=flow[:,:,1]  # + = wps点要下移才能到app => app相对wps该点偏上

# 按 y 带、x 段统计 fy（app 相对 wps 的垂直偏移）
print('fy = 把WPS点移到app的位移；负=app该处比WPS偏上(需下移app)')
print('      x=.15  .35  .55  .75  .90')
for ylo,yhi in [(0.1,0.25),(0.25,0.4),(0.4,0.55),(0.55,0.7),(0.7,0.85),(0.85,0.98)]:
    y0,y1=int(Hh*ylo),int(Hh*yhi)
    vals=[]
    for xc in [0.15,0.35,0.55,0.75,0.9]:
        x0,x1=int(ww*(xc-0.05)),int(ww*(xc+0.05))
        vals.append('%+6.1f'%np.median(fy[y0:y1,x0:x1]))
    print('y[%.2f,%.2f]: '%(ylo,yhi)+' '.join(vals))

# 同一 y 带内左右差（倾斜量）
print('\n倾斜量 = fy(右x=.85) - fy(左x=.15)：')
for ylo,yhi in [(0.1,0.25),(0.25,0.4),(0.4,0.55),(0.55,0.7),(0.7,0.85),(0.85,0.98)]:
    y0,y1=int(Hh*ylo),int(Hh*yhi)
    l=np.median(fy[y0:y1,int(ww*0.1):int(ww*0.2)])
    r=np.median(fy[y0:y1,int(ww*0.8):int(ww*0.9)])
    print('y[%.2f,%.2f]: 左%+6.1f 右%+6.1f  差=%+6.1f'%(ylo,yhi,l,r,r-l))
