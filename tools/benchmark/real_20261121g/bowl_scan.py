#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""以视觉为准：对下半页施加"中段上提"碗状场，扫描幅度 A，拼成对比图肉眼选。"""
import cv2
import numpy as np
import os

D=os.path.dirname(os.path.abspath(__file__))
im=cv2.imread(os.path.join(D,'user_new_v79.jpg'),cv2.IMREAD_GRAYSCALE)
Hh=1400
im=cv2.resize(im,(int(im.shape[1]*Hh/im.shape[0]),Hh),interpolation=cv2.INTER_AREA)
h,w=im.shape
xs=np.arange(w)/w
u=(xs-0.5)/0.42
shape=np.clip(1-u*u,0,1)  # 中段=1, 两端=0

def smoothstep(t):
    t=np.clip(t,0,1); return t*t*(3-2*t)

def make(A, y0f=0.45, y1f=0.97):
    # A(y)：y0 之前为0，y0..y1 平滑升到 A，之后保持
    yy=np.arange(h)/h
    Ay=A*smoothstep((yy-y0f)/(y1f-y0f))
    dy=(-Ay[:,None])*shape[None,:]
    mapx=np.tile(np.arange(w,dtype=np.float32),(h,1))
    mapy=np.arange(h,dtype=np.float32)[:,None]+dy.astype(np.float32)
    mapy=np.clip(mapy,0,h-1).astype(np.float32)
    return cv2.remap(im,mapx,mapy,cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE)

# 下半页正文区展示
ya,yb=int(h*0.5),int(h*0.97)
def crop(x): return x[ya:yb,:]
W=560
rs=lambda x: cv2.resize(crop(x),(W,int((yb-ya)*W/w)),interpolation=cv2.INTER_AREA)
Hs=rs(im).shape[0]
pad=lambda x: np.vstack([x,np.full((Hs-x.shape[0],x.shape[1]),255,np.uint8)])
panels=[('orig A=0',im)]
for A in [8,16,28,42]:
    panels.append(('A=%d'%A,make(A)))
imgs=[]
for name,p in panels:
    c=rs(p)
    cv2.putText(c,name,(8,20),cv2.FONT_HERSHEY_SIMPLEX,0.6,(0,0,0),2)
    imgs.append(pad(c))
sep=np.full((Hs,8),160,np.uint8)
out=imgs[0]
for x in imgs[1:]:
    out=np.hstack([out,sep,x])
cv2.imwrite(os.path.join(D,'bowl_scan.png'),out)
print('saved bowl_scan.png  panels:',[n for n,_ in panels])
