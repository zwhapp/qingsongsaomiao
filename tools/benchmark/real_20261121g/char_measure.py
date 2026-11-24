#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""用连通域(汉字)中心测行弯曲：比墨迹重心稳定，字符是离散的不会被表格线污染。"""
import cv2
import numpy as np
import os

D=os.path.dirname(os.path.abspath(__file__))
im=cv2.imread(os.path.join(D,'user_new_v79.jpg'),cv2.IMREAD_GRAYSCALE)
Hh=1400
im=cv2.resize(im,(int(im.shape[1]*Hh/im.shape[0]),Hh),interpolation=cv2.INTER_AREA)
h,w=im.shape
bw=(im<170).astype(np.uint8)*255

# 膨胀把同一字的笔画连起来（字符级连通域）
k=cv2.getStructuringElement(cv2.MORPH_RECT,(3,3))
m=cv2.dilate(bw,k,iterations=1)
n,lab,stats,cent=cv2.connectedComponentsWithStats(m,8)
chars=[]
for i in range(1,n):
    x,y,ww,hh,area=stats[i]
    if 6<=hh<=45 and 6<=ww<=45 and area>=25:   # 单字尺寸
        chars.append((cent[i][0],cent[i][1],x,y,ww,hh))
chars=np.array(chars)
print('chars detected',len(chars))
# 画出来看
vis=cv2.cvtColor(im,cv2.COLOR_GRAY2BGR)
for cx,cy,x,y,ww,hh in chars:
    cv2.rectangle(vis,(int(x),int(y)),(int(x+ww),int(y+hh)),(0,0,255),1)
cv2.imwrite(os.path.join(D,'chars_detected.png'),vis[::2,::2])

# 按 y 聚类成行（字符中心 y 相近，容差随弯曲放宽）
chars=chars[np.argsort(chars[:,1])]
rows=[]
used=np.zeros(len(chars),bool)
for i in range(len(chars)):
    if used[i]: continue
    grp=[i]; used[i]=True
    cy0=chars[i,1]
    for j in range(i+1,len(chars)):
        if used[j]: continue
        if chars[j,1]-cy0<=22 and abs(chars[j,0]-chars[i,0])<w:
            grp.append(j); used[j]=True
        elif chars[j,1]-cy0>22:
            break
    if len(grp)<6: continue
    g=chars[grp]
    rows.append((g[:,0].min(),g[:,0].max(),g[:,1].mean(),len(grp)))
rows=sorted(rows,key=lambda r:r[2])
print('rows',len(rows))
print('  ymid    xmin  xmax   n')
for r in rows: print('  %5.0f  %4.0f %4.0f  %3d'%(r[2],r[0],r[1],r[3]))

# 对每行：用字符中心 y 对 x 拟合二次，得到中段下凹 c
print('\n每行中段下凹 c (正=中段低, 用字符中心):')
for r in rows:
    xmin,xmax,ymid,nn=r
    g=chars[(chars[:,1]>=ymid-20)&(chars[:,1]<=ymid+20)&(chars[:,0]>=xmin)&(chars[:,0]<=xmax)]
    if len(g)<8: continue
    xn=(g[:,0]-(xmin+xmax)/2)/((xmax-xmin)/2)
    A=np.vstack([np.ones_like(xn),xn,xn*xn]).T
    co,*_=np.linalg.lstsq(A,g[:,1],rcond=None)
    c=co[2]  # 二次系数≈中段相对两端下凹/4
    print('  ymid=%5.0f n=%3d  slope=%+6.2f  c2=%+6.2f  中段下凹≈%+5.1f'%(ymid,len(g),co[1],co[2],co[2]))
