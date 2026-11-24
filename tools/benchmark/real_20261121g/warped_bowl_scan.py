#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""在灰度 warped 图上扫描"随 y 增长的碗状上提"场，肉眼选最佳幅度。
只在 y>y0 的正文区作用，表格区(y<y0)不动。"""
import cv2, numpy as np, os
D=os.path.dirname(os.path.abspath(__file__))
im=cv2.imread(os.path.join(D,'dump_p64_warped_before_rc.png'),cv2.IMREAD_GRAYSCALE)
Hh=1400
im=cv2.resize(im,(int(im.shape[1]*Hh/im.shape[0]),Hh),interpolation=cv2.INTER_AREA)
h,w=im.shape
xs=np.arange(w)/w
u=(xs-0.5)/0.45
shape=np.clip(1-u*u,0,1)
yy=np.arange(h)/h

def make(A, y0=0.5, power=1.5):
    t=np.clip((yy-y0)/(1-y0),0,1)**power
    Ay=A*t
    dy=(-Ay[:,None])*shape[None,:]
    mapx=np.tile(np.arange(w,dtype=np.float32),(h,1))
    mapy=np.arange(h,dtype=np.float32)[:,None]+dy.astype(np.float32)
    mapy=np.clip(mapy,0,h-1).astype(np.float32)
    return cv2.remap(im,mapx,mapy,cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE)

# 下半页正文区
ya,yb=int(h*0.48),h
def crop(x): return x[ya:yb,:]
W=620
rs=lambda x: cv2.resize(crop(x),(W,int((yb-ya)*W/w)),interpolation=cv2.INTER_AREA)
Hs=rs(im).shape[0]
pad=lambda x: np.vstack([x,np.full((Hs-x.shape[0],x.shape[1]),255,np.uint8)])
panels=[('orig',im),('A=15',make(15)),('A=30',make(30)),('A=50',make(50)),('A=75',make(75))]
imgs=[]
for name,p in panels:
    c=rs(p); cv2.putText(c,name,(8,24),cv2.FONT_HERSHEY_SIMPLEX,0.7,(0,0,0),2); imgs.append(pad(c))
sep=np.full((Hs,10),160,np.uint8)
out=imgs[0]
for x in imgs[1:]: out=np.hstack([out,sep,x])
cv2.imwrite(os.path.join(D,'warped_bowl_scan.png'),out)
print('saved',out.shape)
