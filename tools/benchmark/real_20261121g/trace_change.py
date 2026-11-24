#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""精确追踪：用户新图(v79输出) vs 旧版app输出，逐 y 带看像素改动分布，
并生成下半页放大对比。判断第三程改动是否落在了用户抱怨的下半页。"""
import cv2
import numpy as np
import os

D=os.path.dirname(os.path.abspath(__file__))
def rd(n): return cv2.imread(os.path.join(D,n),cv2.IMREAD_GRAYSCALE)
old=rd('app.jpg'); new=rd('user_new_v79.jpg')
Hh=1400
rs=lambda im: cv2.resize(im,(int(im.shape[1]*Hh/im.shape[0]),Hh),interpolation=cv2.INTER_AREA)
O,N=rs(old),rs(new)
# 用 ECC 仿射对齐到同一坐标（消除整体缩放/平移差）
warp=np.eye(2,3,dtype=np.float32)
try:
    cv2.findTransformECC(O,N,warp,cv2.MOTION_AFFINE,
        (cv2.TERM_CRITERIA_EPS|cv2.TERM_CRITERIA_COUNT,300,1e-6),None,5)
    Nal=cv2.warpAffine(N,warp,(O.shape[1],O.shape[0]),flags=cv2.INTER_LINEAR+cv2.WARP_INVERSE_MAP)
except Exception as e:
    print('ECC fail',e); Nal=N
print('warp=',warp.round(4).tolist())
d=cv2.absdiff(O,Nal)
print('\n逐 y 带改动分布（changed=灰差>50 的比例, meanAbsDif）:')
for lo,hi in [(0,.15),(.15,.3),(.3,.45),(.45,.55),(.55,.7),(.7,.85),(.85,1.0)]:
    y0,y1=int(Hh*lo),int(Hh*hi)
    dd=d[y0:y1,:]
    print('y[%.2f,%.2f]: changed=%5.1f%%  meanAbs=%5.1f'%(lo,hi,100*cv2.countNonZero(dd>50)/dd.size,dd.mean()))

# 下半页并排 + 差异
y0,y1=int(Hh*0.5),Hh
a=O[y0:y1,:]; b=Nal[y0:y1,:]; df=d[y0:y1,:]
W=760
rr=lambda x: cv2.resize(x,(W,int(x.shape[0]*W/x.shape[1])),interpolation=cv2.INTER_AREA)
a,b,df=rr(a),rr(b),rr(df)
Hh2=max(a.shape[0],b.shape[0])
pad=lambda x: np.vstack([x,np.full((Hh2-x.shape[0],x.shape[1]),255,np.uint8)])
sep=np.full((Hh2,10),128,np.uint8)
cv2.imwrite(os.path.join(D,'trace_old_new_bottom.png'),np.hstack([pad(a),sep,pad(b),sep,pad(df)]))
print('\nsaved trace_old_new_bottom.png (旧版 | 新版v79 | 差异)')
