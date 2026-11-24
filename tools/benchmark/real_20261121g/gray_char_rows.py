#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""在灰度 warped 图上用连通域字符中心测逐行倾斜。
灰度图字符笔画清晰、二值后不会像成品图那样粘成一片。
"""
import cv2, numpy as np, os
D=os.path.dirname(os.path.abspath(__file__))
im=cv2.imread(os.path.join(D,'dump_p64_warped_before_rc.png'),cv2.IMREAD_GRAYSCALE)
# 工作尺度
Hh=1200
im=cv2.resize(im,(int(im.shape[1]*Hh/im.shape[0]),Hh),interpolation=cv2.INTER_AREA)
h,w=im.shape
# 自适应二值
bw=cv2.adaptiveThreshold(im,255,cv2.ADAPTIVE_THRESH_GAUSSIAN_C,cv2.THRESH_BINARY_INV,31,15)
# 形态学闭：连接断笔成字，但不跨字
k=cv2.getStructuringElement(cv2.MORPH_RECT,(3,3))
m=cv2.morphologyEx(bw,cv2.MORPH_CLOSE,k,iterations=1)
n,lab,stats,cent=cv2.connectedComponentsWithStats(m,8)
chars=[]
for i in range(1,n):
    x,y,ww,hh,area=stats[i]
    if 5<=hh<=40 and 4<=ww<=40 and area>=20 and 0.08*w<x<0.92*w:
        chars.append((cent[i][0],cent[i][1]))
chars=np.array(chars)
print('chars',len(chars))
vis=cv2.cvtColor(im,cv2.COLOR_GRAY2BGR)
for cx,cy in chars: cv2.circle(vis,(int(cx),int(cy)),2,(0,0,255),-1)
cv2.imwrite(os.path.join(D,'gray_chars.png'),vis[::2,::2])

# 行聚类：按 y 排序，相邻字符 y 差 < 该行字高一半则同行
chars=chars[np.argsort(chars[:,1])]
rows=[]; used=np.zeros(len(chars),bool)
for i in range(len(chars)):
    if used[i]:continue
    grp=[i];used[i]=True; base=chars[i,1]
    for j in range(i+1,len(chars)):
        if used[j]:continue
        dy=chars[j,1]-base
        if dy<=25: grp.append(j);used[j]=True
        elif dy>40: break
    g=chars[grp]
    if len(g)>=8 and g[:,0].max()-g[:,0].min()>0.3*w:
        rows.append(g)
rows=sorted(rows,key=lambda g:g[:,1].mean())
print('rows',len(rows))
print('\n ymid    n   xmin  xmax   斜率(右-左)  中段下凹c2')
for g in rows:
    xmin,xmax=g[:,0].min(),g[:,0].max(); ymid=g[:,1].mean()
    xn=(g[:,0]-(xmin+xmax)/2)/((xmax-xmin)/2)
    A=np.vstack([np.ones_like(xn),xn,xn*xn]).T
    co,*_=np.linalg.lstsq(A,g[:,1],rcond=None)
    print('%5.0f  %3d  %4.0f %4.0f   %+7.2f      %+7.2f'%(ymid,len(g),xmin,xmax,co[1],co[2]))
