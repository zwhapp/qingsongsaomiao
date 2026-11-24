#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""精确复刻现有两程铺平，仅替换 rowBands 为可切分长带的版本，验证下半页曲率。"""
import cv2, numpy as np, os
D = os.path.dirname(os.path.abspath(__file__))
G = cv2.imread(os.path.join(D, 'dump_p64_dwgray.png'), cv2.IMREAD_GRAYSCALE)
h, w = G.shape
STRIPS = 18
LINE_MAX_SHIFT_RATIO = 0.04
DW_TWIST_MAX_SHIFT_RATIO = 0.05
DW_TWIST_R_MARGIN = 0.05


def ink_mask(gray):
    shorter = min(gray.shape)
    sigma = max(3.0, shorter*0.02)
    bg = cv2.GaussianBlur(gray,(0,0),sigma)
    norm = np.clip(gray.astype(np.float32)/np.maximum(bg.astype(np.float32),1)*255,0,255).astype(np.uint8)
    block = max(21,int(shorter*0.045))
    if block%2==0:block+=1
    ink = cv2.adaptiveThreshold(norm,255,cv2.ADAPTIVE_THRESH_GAUSSIAN_C,cv2.THRESH_BINARY_INV,block,12)
    H,W=ink.shape
    n,lab,st,_=cv2.connectedComponentsWithStats((ink>0).astype(np.uint8),8)
    for i in range(1,n):
        cw,ch=st[i,2],st[i,3]
        if (ch>H*0.25 and cw<=max(6,W*0.012)) or (cw>W*0.5 and ch<=max(4,H*0.006)):
            ink[lab==i]=0
    return ink>0


def row_bands_strict(ink):
    H,W=ink.shape;proj=ink.sum(axis=1);thr=max(4.0,W*0.012)
    out=[];y=0
    while y<H:
        if proj[y]>thr:
            y0=y
            while y<H and proj[y]>thr:y+=1
            if 6<=y-y0<=H*0.10:out.append((y0,y))
        else:y+=1
    return out


def split_long_bands(ink, max_frac=0.10, valley_rel=0.45, min_h=6):
    """改进版：长带用局部谷值二次切分。"""
    H,W=ink.shape;proj=ink.sum(axis=1).astype(float)
    sm=cv2.GaussianBlur(proj.reshape(-1,1),(1,9),0).ravel()
    thr=max(4.0,W*0.012)
    blocks=[];y=0
    while y<H:
        if sm[y]>thr:
            y0=y
            while y<H and sm[y]>thr:y+=1
            blocks.append((y0,y))
        else:y+=1
    out=[]
    maxlen=H*max_frac
    for (y0,y1) in blocks:
        if y1-y0<=maxlen:
            out.append((y0,y1));continue
        seg=sm[y0:y1]
        # 谷值阈值：局部滑窗最小值 + 全局比例
        vthr=seg.mean()*valley_rel
        cut=[y0]
        for yy in range(y0+3,y1-3):
            if sm[yy]<=vthr and sm[yy]<=sm[yy-2] and sm[yy]<=sm[yy+2]:
                if yy-cut[-1]>=min_h:
                    cut.append(yy)
        cut.append(y1)
        for a,b in zip(cut[:-1],cut[1:]):
            if b-a>=min_h:
                out.append((a,b))
    return out


def text_range(ink,bands,ratio=0.30):
    W=ink.shape[1];cols=np.zeros(W,np.int32)
    for a,b in bands:cols+=ink[a:b,:].sum(axis=0).astype(np.int32)
    if cols.max()<=0:return None
    thr=max(3,int(cols.max()*ratio));gap=max(8,int(W*0.015))
    best=(-1,-1);i=0
    while i<W:
        if cols[i]>thr:
            last=j=i
            while j<W:
                if cols[j]>thr:last,j=j,j+1
                else:
                    k=j
                    while k<W and k-last<=gap and cols[k]<=thr:k+=1
                    if k<W and cols[k]>thr:j=k
                    else:break
            if best[0]<0 or last-i>best[1]-best[0]:best=(i,last)
            i=max(j,i+1)
        else:i+=1
    return best if best[0]>=0 else None


def estimate_line_field(ink,bands):
    H,W=ink.shape;n=len(bands)
    rng=text_range(ink,bands)
    if rng is None:return None
    edges=[int(W*j/STRIPS) for j in range(STRIPS+1)]
    cen=np.full((n,STRIPS),np.nan)
    for i,(y0,y1) in enumerate(bands):
        bh=y1-y0
        if bh<6:continue
        for j in range(STRIPS):
            sx0,sw=edges[j],edges[j+1]-edges[j]
            if sw<8:continue
            if edges[j+1]<rng[0]-W*0.02 or sx0>rng[1]+W*0.02:continue
            rs=ink[y0:y1,sx0:sx0+sw].sum(axis=1);tot=rs.sum()
            if tot>=0.05*sw*bh:
                cen[i,j]=(rs*np.arange(bh)).sum()/tot+y0
    base=np.nanmedian(cen,axis=1)
    if np.isfinite(base).sum()<4:return None
    a=np.zeros(STRIPS);b=np.zeros(STRIPS);ok=np.zeros(STRIPS,bool)
    for j in range(STRIPS):
        idx=[i for i in range(n) if np.isfinite(cen[i,j]) and np.isfinite(base[i])]
        if len(idx)<5:continue
        z=np.array(idx,float);d=np.array([cen[i,j]-base[i] for i in idx])
        den=len(idx)*(z*z).sum()-z.sum()**2
        if abs(den)<1e-6:continue
        b[j]=(len(idx)*(z*d).sum()-z.sum()*d.sum())/den
        a[j]=(d.sum()-b[j]*z.sum())/len(idx);ok[j]=True
    if ok.sum()<3:return None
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
    a2=np.zeros(STRIPS);b2=np.zeros(STRIPS)
    for j in range(STRIPS):
        j0,j1=max(0,j-1),min(STRIPS-1,j+1)
        a2[j]=a[j0]*.25+a[j]*.5+a[j1]*.25
        b2[j]=b[j0]*.25+b[j]*.5+b[j1]*.25
    lim=max(2.0,H*LINE_MAX_SHIFT_RATIO);bLim=2*lim/max(1,n-1)
    a2=np.clip(a2,-lim,lim);b2=np.clip(b2,-bLim,bLim)
    return a2,b2,max(1,n-1)


def apply_field(src,a,b,rows):
    H,W=src.shape;ax=np.zeros(W);bx=np.zeros(W)
    for x in range(W):
        p=x/W*STRIPS-0.5
        j0=int(np.floor(np.clip(p,0,STRIPS-1)));j1=min(STRIPS-1,j0+1);t=np.clip(p-j0,0,1)
        ax[x]=a[j0]*(1-t)+a[j1]*t;bx[x]=b[j0]*(1-t)+b[j1]*t
    mapX=np.tile(np.arange(W,dtype=np.float32),(H,1));mapY=np.empty((H,W),np.float32)
    r=np.arange(H)/(H-1)*rows
    for x in range(W):
        mapY[:,x]=np.clip(np.arange(H)+ax[x]+bx[x]*r,0,H-1).astype(np.float32)
    return cv2.remap(src,mapX,mapY,cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE)


def curvature_score(gray):
    """Otsu 口径 —— 与 Kotlin lineCurvatureScore 一致（用于闸门）。"""
    bw=cv2.threshold(gray,0,255,cv2.THRESH_BINARY_INV+cv2.THRESH_OTSU)[1]
    H,W=bw.shape;proj=(bw>0).sum(axis=1);thr=max(3.0,W*0.003)
    scores=[]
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
        scores.append(abs(c[2])/W)
    return np.median(scores) if scores else 0.0


if __name__=='__main__':
    ink=ink_mask(G)
    strict=row_bands_strict(ink)
    print(f'strict bands n={len(strict)}: {strict}')
    curv0=curvature_score(G)
    print(f'曲率(闸门口径) before={curv0*100:.3f}%')
    for rel in [0.5,0.45,0.4,0.35]:
        bands=split_long_bands(ink,valley_rel=rel)
        print(f'\nrel={rel} bands n={len(bands)}')
        f=estimate_line_field(ink,bands)
        if f is None:
            print('  场估计失败');continue
        a,b,rows=f
        out=apply_field(G,a,b,rows)
        curv1=curvature_score(out)
        cv2.imwrite(os.path.join(D,f'twopass_rel{rel}.png'),out)
        print(f'  曲率(闸门口径) after={curv1*100:.3f}% 改善={(1-curv1/curv0)*100:.0f}% '
              f'|a|={np.median(np.abs(a)):.2f} |b|={np.median(np.abs(b)):.3f} rows={rows}')
