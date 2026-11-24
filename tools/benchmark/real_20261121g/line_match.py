#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""用模板匹配把 WPS 的单个文字行定位到 app 新图，逐行比较弧度。
同一行文字内容 => 直接可比，不受行检测/聚类影响。"""
import cv2
import numpy as np
import os

D=os.path.dirname(os.path.abspath(__file__))
def rd(n): return cv2.imread(os.path.join(D,n),cv2.IMREAD_GRAYSCALE)
new=rd('user_new_v79.jpg'); wps=rd('wps.jpg'); old=rd('app.jpg')
Hh=1400
rs=lambda im:(cv2.resize(im,(int(im.shape[1]*Hh/im.shape[0]),Hh),interpolation=cv2.INTER_AREA))
N,W,O=rs(new),rs(wps),rs(old)

# 在 WPS 中手动草测几个"平直参考行"的 y 中心（WPS 完全平直，这些是单行文字带）
# 用投影找 WPS 的行带
def bands(im):
    ink=(im<150).astype(np.uint8)
    x0,x1=int(0.08*im.shape[1]),int(0.92*im.shape[1])
    p=ink[:,x0:x1].sum(1).astype(float)
    p=np.convolve(p,np.ones(3)/3,'same')
    thr=p.max()*0.25
    on=p>thr; seg=[];i=0
    while i<len(on):
        if not on[i]: i+=1;continue
        a=i
        while i<len(on) and on[i]:i+=1
        if 10<=i-a<=40: seg.append((a,i))
    return seg
wb=bands(W); print('WPS bands',len(wb))
# 取下半页若干行作为模板
sel=[b for b in wb if b[0]>Hh*0.5][:10]

def curvature_in(im, band):
    """给定行带(y0,y1)，用行带内每列墨迹重心二次拟合，返回中段下凹c和斜率。"""
    y0,y1=band; h,w=im.shape
    sub=(im[y0:y1,:]<150).astype(float)
    mass=sub.sum(0)
    cols=np.where(mass>=2)[0]
    cols=cols[(cols>0.08*w)&(cols<0.92*w)]
    if len(cols)<0.3*w: return None
    yy=np.arange(y0,y1,dtype=float)
    cen=(sub[:,cols]*yy[:,None]).sum(0)/mass[cols]
    xx=cols.astype(float)/w
    A=np.vstack([np.ones_like(xx),xx-0.5,(xx-0.5)**2]).T
    co,*_=np.linalg.lstsq(A,cen,rcond=None)
    return co[1],co[2]*4  # 斜率(右-左), 中段相对两端下凹

print('\n同一文字内容行：WPS模板定位到 old/new，比较弯曲')
print('WPS行y    | WPS(c,slope) | old(c,slope) | new(c,slope)')
for b in sel:
    y0,y1=b
    # 模板取该行中间一段（避开两端），在 old/new 中垂直搜索对齐
    xt0,xt1=int(0.3*W.shape[1]),int(0.7*W.shape[1])
    tmpl=W[y0:y1,xt0:xt1]
    if tmpl.size==0: continue
    def locate(im):
        res=cv2.matchTemplate(im[max(0,y0-60):min(im.shape[0],y1+60),xt0:xt1],tmpl,cv2.TM_CCOEFF_NORMED)
        _,mv,_,loc=cv2.minMaxLoc(res)
        yy=max(0,y0-60)+loc[1]
        return (yy,yy+(y1-y0))
    bo=locate(O); bn=locate(N)
    cw=curvature_in(W,b); co=curvature_in(O,bo); cn=curvature_in(N,bn)
    if None in (cw,co,cn): continue
    print('y=%4d     c=%+5.1f s=%+5.1f | c=%+5.1f s=%+5.1f | c=%+5.1f s=%+5.1f'%
          (y0,cw[0],cw[1],co[0],co[1],cn[0],cn[1]))
