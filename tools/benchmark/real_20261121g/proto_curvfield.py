#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""正确方案：测每行中段相对两端的下垂量 c(y)，构造垂直抛物线校正场 dy = c(y)*(1-(2x/w-1)^2)。"""
import cv2, numpy as np, os
D = os.path.dirname(os.path.abspath(__file__))
G = cv2.imread(os.path.join(D, 'dump_p64_dwgray.png'), cv2.IMREAD_GRAYSCALE)
h, w = G.shape


def ink_mask(gray):
    shorter = min(gray.shape)
    sigma = max(3.0, shorter*0.02)
    bg = cv2.GaussianBlur(gray,(0,0),sigma)
    norm = np.clip(gray.astype(np.float32)/np.maximum(bg.astype(np.float32),1)*255,0,255).astype(np.uint8)
    block = max(21,int(shorter*0.045))
    if block%2==0:block+=1
    ink = cv2.adaptiveThreshold(norm,255,cv2.ADAPTIVE_THRESH_GAUSSIAN_C,cv2.THRESH_BINARY_INV,block,12)
    n,lab,st,_=cv2.connectedComponentsWithStats((ink>0).astype(np.uint8),8)
    for i in range(1,n):
        cw,ch=st[i,2],st[i,3]
        if (ch>h*0.25 and cw<=max(6,w*0.012)) or (cw>w*0.5 and ch<=max(4,h*0.006)):
            ink[lab==i]=0
    return ink>0


def row_curvature_profile(gray, min_span=0.30):
    """测每行：顶端轮廓二次系数 c（u^2 项，u∈[-1,1]），返回 (y中心, c_px)。"""
    bw = cv2.threshold(gray,0,255,cv2.THRESH_BINARY_INV+cv2.THRESH_OTSU)[1]
    H,W=bw.shape
    proj=(bw>0).sum(axis=1);thr=max(3.0,W*0.003)
    out=[]
    y=0
    while y<H:
        if proj[y]<=thr:y+=1;continue
        y0=y
        while y<H and proj[y]>thr:y+=1
        bh=y-y0
        if bh<8 or bh>H*0.10:continue
        sub=bw[y0:y,:]>0;anyink=sub.any(axis=0)
        if not anyink.any():continue
        top=np.full(W,-1,np.int32);top[anyink]=sub.argmax(axis=0)[anyink]
        xs=np.where(top>=0)[0]
        if len(xs)==0:continue
        x0,x1=int(xs[0]),int(xs[-1]);span=x1-x0
        if span<W*min_span:continue
        rad=max(1,span//80);xl=[];vl=[]
        for x in range(x0,x1+1):
            vv=top[max(x0,x-rad):min(x1+1,x+rad+1)];vv=vv[vv>=0]
            if len(vv)==0:continue
            xl.append(float(x));vl.append(float(np.median(vv)))
        if len(xl)<40:continue
        xx=np.array(xl);vv=np.array(vl)
        u=(xx-(x0+x1)/2)/(span/2)
        A=np.vstack([np.ones_like(u),u,u*u]).T
        coef=np.linalg.lstsq(A,vv,rcond=None)[0]
        # coef[2] = u^2 项像素；曲线 v = c0+c1*u+c2*u^2
        out.append(((y0+y)/2.0, coef[2], x0, x1))
    return out


def curvature_score_detail(gray):
    rows=row_curvature_profile(gray)
    H=gray.shape[0]
    up=[abs(r[1])/gray.shape[1] for r in rows if r[0]<H*0.5]
    lo=[abs(r[1])/gray.shape[1] for r in rows if r[0]>=H*0.5]
    return (np.median(up) if up else 0, np.median(lo) if lo else 0, len(up), len(lo), rows)


def apply_curve_field(src, prof, strength=1.0):
    """对每行测得的 c：dy = -c*(1-u^2) 拉平（u基于正文列范围）。"""
    H,W=src.shape
    if len(prof)<4:return src.copy()
    ys=np.array([p[0] for p in prof]);cs=np.array([p[1] for p in prof])
    # 稳健限幅
    med=np.median(cs);mad=np.median(np.abs(cs-med))*1.4826+1e-6
    cs=np.clip(cs,med-3*mad,med+3*mad)
    # y -> c 线性插值 + 边界常数延拓
    mapX=np.tile(np.arange(W,dtype=np.float32),(H,1))
    mapY=np.empty((H,W),np.float32)
    # 正文列范围取所有行 x0/x1 中位
    x0=int(np.median([p[2] for p in prof]));x1=int(np.median([p[3] for p in prof]))
    u=(np.arange(W)-x0)/max(1,(x1-x0)/2.0)
    shape=np.clip(1-u*u,0,1)
    yr=np.arange(H)
    cprof=np.interp(yr,ys,cs,left=cs[0],right=cs[-1])*strength
    # 只在中段施加，两端不动；限幅
    maxc=max(2.0,H*0.02)
    for x in range(W):
        dy=-cprof*shape[x]
        dy=np.clip(dy,-maxc,maxc)
        mapY[:,x]=np.clip(yr+dy,0,H-1).astype(np.float32)
    return cv2.remap(src,mapX,mapY,cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE)


if __name__=='__main__':
    up,lo,nu,nl,rows=curvature_score_detail(G)
    print(f'原始 上半曲率={up:.5f}(n{nu}) 下半曲率={lo:.5f}(n{nl})')
    print('实测每行二次系数 c_px (y, c):')
    for r in rows:
        print(f'  y={r[0]:6.1f} c={r[1]:+7.2f} span={r[3]-r[2]}')
    for st in [0.5,0.8,1.0]:
        out=apply_curve_field(G,rows,st)
        cv2.imwrite(os.path.join(D,f'curve_st{st}.png'),out)
        u,l,nu2,nl2,_=curvature_score_detail(out)
        print(f'strength={st}: 上={u:.5f}(n{nu2}) 下={l:.5f}(n{nl2})')
