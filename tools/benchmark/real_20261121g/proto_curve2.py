#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""曲率场正确验证：用改进bands测每行中段下凹 c，施加 dy=-c*(1-u^2)，同口径测 before/after。"""
import cv2, numpy as np, os
from proto_two_pass import ink_mask, split_long_bands, text_range
D = os.path.dirname(os.path.abspath(__file__))
G = cv2.imread(os.path.join(D, 'dump_p64_dwgray.png'), cv2.IMREAD_GRAYSCALE)
h, w = G.shape


def measure_row_curv(gray, bands, rng, min_frac=0.30):
    """对每个 band，用顶端轮廓二次拟合测中段下凹 c_px。返回 (y,c,x0,x1)。"""
    bw = cv2.threshold(gray,0,255,cv2.THRESH_BINARY_INV+cv2.THRESH_OTSU)[1]
    H,W=bw.shape
    out=[]
    for (y0,y1) in bands:
        bh=y1-y0
        if bh<8:continue
        sub=bw[y0:y1,:]>0
        anyink=sub.any(axis=0)
        if not anyink.any():continue
        top=np.full(W,-1,np.int32);top[anyink]=sub.argmax(axis=0)[anyink]
        xs=np.where(top>=0)[0]
        if len(xs)==0:continue
        x0,x1=int(xs[0]),int(xs[-1]);span=x1-x0
        if span<W*min_frac:continue
        # 限定正文列范围内
        cx0=max(x0,rng[0]);cx1=min(x1,rng[1])
        if cx1-cx0<W*0.2:continue
        rad=max(1,(cx1-cx0)//60)
        xl=[];vl=[]
        for x in range(cx0,cx1+1):
            vv=top[max(x0,x-rad):min(x1+1,x+rad+1)];vv=vv[vv>=0]
            if len(vv)==0:continue
            xl.append(float(x));vl.append(float(np.median(vv)))
        if len(xl)<30:continue
        xx=np.array(xl);vv=np.array(vl)
        u=(xx-(cx0+cx1)/2)/((cx1-cx0)/2)
        A=np.vstack([np.ones_like(u),u,u*u]).T
        coef=np.linalg.lstsq(A,vv,rcond=None)[0]
        out.append(((y0+y1)/2.0, coef[2], cx0, cx1))
    return out


def apply_curve(src, prof, strength=0.8):
    H,W=src.shape
    if len(prof)<4:return src.copy(),0
    ys=np.array([p[0] for p in prof]);cs=np.array([p[1] for p in prof])
    med=np.median(cs);mad=np.median(np.abs(cs-med))*1.4826+1e-6
    cs=np.clip(cs,med-2.5*mad,med+2.5*mad)*strength
    x0=int(np.median([p[2] for p in prof]));x1=int(np.median([p[3] for p in prof]))
    u=(np.arange(W)-(x0+x1)/2)/max(1,(x1-x0)/2)
    shape=np.clip(1-u*u,0,1)
    yr=np.arange(H)
    cprof=np.interp(yr,ys,cs,left=cs[0],right=cs[-1])
    maxc=max(2.0,H*0.015)
    mapX=np.tile(np.arange(W,dtype=np.float32),(H,1));mapY=np.empty((H,W),np.float32)
    for x in range(W):
        dy=np.clip(-cprof*shape[x],-maxc,maxc)
        mapY[:,x]=np.clip(yr+dy,0,H-1).astype(np.float32)
    out=cv2.remap(src,mapX,mapY,cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE)
    return out, max(abs(cprof))


def curv_metric(gray, bands, rng):
    prof=measure_row_curv(gray,bands,rng)
    H=gray.shape[0]
    up=[abs(p[1])/gray.shape[1] for p in prof if p[0]<H*0.5]
    lo=[abs(p[1])/gray.shape[1] for p in prof if p[0]>=H*0.5]
    return (np.median(up) if up else 0,np.median(lo) if lo else 0,len(up),len(lo),prof)


if __name__=='__main__':
    ink=ink_mask(G)
    bands=split_long_bands(ink,valley_rel=0.45)
    rng=text_range(ink,bands)
    print(f'bands n={len(bands)} rng={rng}')
    u0,l0,nu0,nl0,prof0=curv_metric(G,bands,rng)
    print(f'原始 曲线上={u0:.5f}(n{nu0}) 曲线下={l0:.5f}(n{nl0})')
    print('每行 c_px:')
    for p in prof0:
        print(f'  y={p[0]:6.1f} c={p[1]:+7.2f}')
    for st in [0.5,0.7,0.9,1.0]:
        out,mx=apply_curve(G,prof0,st)
        cv2.imwrite(os.path.join(D,f'curve2_st{st}.png'),out)
        bands2=split_long_bands(ink_mask(out),valley_rel=0.45)
        rng2=text_range(ink_mask(out),bands2)
        u1,l1,nu1,nl1,_=curv_metric(out,bands2,rng2)
        print(f'st={st} maxc={mx:.2f}: 上={u1:.5f}(n{nu1}) 下={l1:.5f}(n{nl1}) '
              f'总改善={(1-(u1+l1)/(u0+l0))*100:+.0f}%')
