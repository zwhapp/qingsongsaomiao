#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""完整离线验证：改进 bands → 行基线场 a(x)+b(x)·r → remap → 下半页曲率/字符对比。"""
import cv2, numpy as np, os
from analyze2 import ink_mask

D = os.path.dirname(os.path.abspath(__file__))
G = cv2.imread(os.path.join(D, 'dump_p64_dwgray.png'), cv2.IMREAD_GRAYSCALE)
h, w = G.shape
STRIPS = 18


def bands_split(ink, rel=0.4):
    proj = ink.sum(axis=1).astype(float)
    sm = cv2.GaussianBlur(proj.reshape(-1,1),(1,9),0).ravel()
    thr = max(4.0, w*0.012)
    blocks=[]; y=0
    while y<h:
        if sm[y]>thr:
            y0=y
            while y<h and sm[y]>thr: y+=1
            blocks.append((y0,y))
        else: y+=1
    out=[]
    for (y0,y1) in blocks:
        if y1-y0<=h*0.10:
            out.append((y0,y1)); continue
        avg=sm[y0:y1].mean(); vthr=avg*rel
        cut=[y0]
        for yy in range(y0+2,y1-2):
            if sm[yy]<=vthr and sm[yy]<=sm[yy-1] and sm[yy]<=sm[yy+1]:
                if yy-cut[-1]>=6: cut.append(yy)
        cut.append(y1)
        for a,b in zip(cut[:-1],cut[1:]):
            if b-a>=6 and b-a<=h*0.10: out.append((a,b))
            elif b-a>h*0.10: out.append((a,a+int(h*0.10)))  # 保底截断
    return out


def text_range(ink, bands, ratio=0.30):
    cols=np.zeros(w,dtype=np.int32)
    for a,b in bands: cols+=ink[a:b,:].sum(axis=0).astype(np.int32)
    thr=max(3,int(cols.max()*ratio)); gap=max(8,int(w*0.015))
    best=(-1,-1);i=0
    while i<w:
        if cols[i]>thr:
            last=j=i
            while j<w:
                if cols[j]>thr: last,j=j,j+1
                else:
                    k=j
                    while k<w and k-last<=gap and cols[k]<=thr:k+=1
                    if k<w and cols[k]>thr:j=k
                    else:break
            if best[0]<0 or last-i>best[1]-best[0]:best=(i,last)
            i=max(j,i+1)
        else:i+=1
    return best if best[0]>=0 else None


def estimate_field(ink, bands):
    n=len(bands)
    rng=text_range(ink,bands)
    edges=[int(w*j/STRIPS) for j in range(STRIPS+1)]
    cen=np.full((n,STRIPS),np.nan)
    for i,(y0,y1) in enumerate(bands):
        bh=y1-y0
        if bh<6:continue
        for j in range(STRIPS):
            sx0,sw=edges[j],edges[j+1]-edges[j]
            if sw<8:continue
            if edges[j+1]<rng[0]-w*0.02 or sx0>rng[1]+w*0.02:continue
            rs=ink[y0:y1,sx0:sx0+sw].sum(axis=1)
            tot=rs.sum()
            if tot>=0.05*sw*bh:
                cen[i,j]=(rs*np.arange(bh)).sum()/tot+y0
    base=np.nanmedian(cen,axis=1)
    a=np.zeros(STRIPS);b=np.zeros(STRIPS);ok=np.zeros(STRIPS,bool)
    for j in range(STRIPS):
        idx=[i for i in range(n) if np.isfinite(cen[i,j]) and np.isfinite(base[i])]
        if len(idx)<5:continue
        z=np.array(idx,float); d=np.array([cen[i,j]-base[i] for i in idx])
        den=len(idx)*(z*z).sum()-z.sum()**2
        if abs(den)<1e-6:continue
        b[j]=(len(idx)*(z*d).sum()-z.sum()*d.sum())/den
        a[j]=(d.sum()-b[j]*z.sum())/len(idx)
        ok[j]=True
    # 缺失条带插值
    for j in range(STRIPS):
        if ok[j]:continue
        l=j-1
        while l>=0 and not ok[l]:l-=1
        r=j+1
        while r<STRIPS and not ok[r]:r+=1
        if l>=0 and r<STRIPS:
            t=(j-l)/(r-l);a[j]=a[l]*(1-t)+a[r]*t;b[j]=b[l]*(1-t)+b[r]*t
        elif l>=0:a[j],b[j]=a[l],b[l]
        elif r<STRIPS:a[j],b[j]=a[r],b[r]
    # 平滑+限幅
    lim=max(2.0,h*0.04); bLim=2.0*lim/max(1,n-1)
    a2=np.zeros(STRIPS);b2=np.zeros(STRIPS)
    for j in range(STRIPS):
        j0,j1=max(0,j-1),min(STRIPS-1,j+1)
        a2[j]=(a[j0]*.25+a[j]*.5+a[j1]*.25)
        b2[j]=(b[j0]*.25+b[j]*.5+b[j1]*.25)
    a2=np.clip(a2,-lim,lim);b2=np.clip(b2,-bLim,bLim)
    return a2,b2,n,rng


def apply_field(src,a,b,rows):
    H,W=src.shape
    ax=np.zeros(W);bx=np.zeros(W)
    for x in range(W):
        p=x/W*STRIPS-0.5
        j0=int(np.floor(np.clip(p,0,STRIPS-1)));j1=min(STRIPS-1,j0+1);t=np.clip(p-j0,0,1)
        ax[x]=a[j0]*(1-t)+a[j1]*t
        bx[x]=b[j0]*(1-t)+b[j1]*t
    maxAbs=np.max(np.abs(ax)+np.abs(bx)*rows)
    mapX=np.tile(np.arange(W,dtype=np.float32),(H,1))
    mapY=np.empty((H,W),np.float32)
    r=np.arange(H)/(H-1)*rows
    for x in range(W):
        mapY[:,x]=np.clip(np.arange(H)+ax[x]+bx[x]*r,0,H-1).astype(np.float32)
    out=cv2.remap(src,mapX,mapY,cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE)
    return out,maxAbs


def line_curv(gray):
    """每行顶端轮廓二次系数中位，分上下半页。"""
    bw=cv2.threshold(gray,0,255,cv2.THRESH_BINARY_INV+cv2.THRESH_OTSU)[1]
    H,W=bw.shape;proj=(bw>0).sum(axis=1);thr=max(3.0,W*0.003)
    lo=[];up=[]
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
        if span<W*0.30:continue
        rad=max(1,span//80);xl=[];vl=[]
        for x in range(x0,x1+1):
            vv=top[max(x0,x-rad):min(x1+1,x+rad+1)];vv=vv[vv>=0]
            if len(vv)==0:continue
            xl.append(x);vl.append(float(np.median(vv)))
        if len(xl)<40:continue
        xx=np.array(xl,float);vv=np.array(vl,float)
        u=(xx-(x0+x1)/2)/(span/2)
        A=np.vstack([np.ones_like(u),u,u*u]).T
        c=np.linalg.lstsq(A,vv,rcond=None)[0]
        (up if (y0+y)/2<H*0.5 else lo).append(abs(c[2])/W)
    return (float(np.median(up)) if up else 0, float(np.median(lo)) if lo else 0,len(up),len(lo))


if __name__=='__main__':
    ink=ink_mask(G)>0
    print('原始曲率 (上,下,n上,n下):',line_curv(G))
    for rel in [0.5,0.4,0.3]:
        bands=bands_split(ink,rel)
        a,b,n,rng=estimate_field(ink,bands)
        out,mx=apply_field(G,a,b,n)
        cv2.imwrite(os.path.join(D,f'proto_full_rel{rel}.png'),out)
        print(f'rel={rel} bands={n} rng={rng} maxShift={mx:.1f} '
              f'|a|med={np.median(np.abs(a)):.2f} |b|med={np.median(np.abs(b)):.3f} '
              f'曲率(上,下)={line_curv(out)}')
