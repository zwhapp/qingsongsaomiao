#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""扫描"随 y 增大的整行剪切"场 dy=-k(y)*(x-0.5)，把右端下坠的正文行拉平。
k(y) 在上半页≈0，下半页线性增大。肉眼选最佳 k_max。"""
import cv2, numpy as np, os
D=os.path.dirname(os.path.abspath(__file__))
im=cv2.imread(os.path.join(D,'dump_p64_warped_before_rc.png'),cv2.IMREAD_GRAYSCALE)
Hh=1400
im=cv2.resize(im,(int(im.shape[1]*Hh/im.shape[0]),Hh),interpolation=cv2.INTER_AREA)
h,w=im.shape
xs=np.arange(w)/w-0.5
yy=np.arange(h)/h

def make(kmax, y0=0.45, power=1.0):
    t=np.clip((yy-y0)/(1-y0),0,1)**power
    K=kmax*t
    dy=(-K[:,None])*xs[None,:]
    mapx=np.tile(np.arange(w,dtype=np.float32),(h,1))
    mapy=np.arange(h,dtype=np.float32)[:,None]+dy.astype(np.float32)
    mapy=np.clip(mapy,0,h-1).astype(np.float32)
    return cv2.remap(im,mapx,mapy,cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE)

# 中下部正文区
ya,yb=int(h*0.42),h
def crop(x): return x[ya:yb,:]
W=560
rs=lambda x: cv2.resize(crop(x),(W,int((yb-ya)*W/w)),interpolation=cv2.INTER_AREA)
Hs=rs(im).shape[0]
pad=lambda x: np.vstack([x,np.full((Hs-x.shape[0],x.shape[1]),255,np.uint8)])
panels=[('orig',im),('k=20',make(20)),('k=40',make(40)),('k=65',make(65)),('k=95',make(95))]
imgs=[]
for n,p in panels:
    c=rs(p);cv2.putText(c,n,(8,24),cv2.FONT_HERSHEY_SIMPLEX,0.7,(0,0,0),2);imgs.append(pad(c))
sep=np.full((Hs,8),160,np.uint8)
out=imgs[0]
for x in imgs[1:]:out=np.hstack([out,sep,x])
cv2.imwrite(os.path.join(D,'shear_scan.png'),out)
print('saved',out.shape)
