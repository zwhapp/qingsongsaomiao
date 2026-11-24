# -*- coding: utf-8 -*-
"""原型：梯形扭曲展平。slope(y) 由各行顶端轮廓拟合，位移场 dy = slope(y)*(x-xmid)。"""
import cv2, numpy as np, os, sys

def bands_of(ink):
    h,w=ink.shape
    proj=ink.sum(1); thr=max(3,int(w*0.003)); on=proj>thr
    rows=[];y=0
    while y<h:
        if on[y]:
            y0=y
            while y<h and on[y]:y+=1
            if 8<=y-y0<=h*0.1:rows.append((y0,y))
        else:y+=1
    return rows

def measure_slopes(gray):
    if len(np.unique(gray))>16:
        _,bw=cv2.threshold(gray,0,255,cv2.THRESH_BINARY_INV+cv2.THRESH_OTSU)
    else:
        bw=np.where(gray<128,255,0).astype(np.uint8)
    ink=bw>0; h,w=ink.shape
    rows=bands_of(ink); out=[]
    for (y0,y1) in rows:
        seg=ink[y0:y1]; cols=np.where(seg.any(0))[0]
        if len(cols)<w*0.3:continue
        x0,x1=cols.min(),cols.max()
        if x1-x0<w*0.25:continue
        tops=[];xs=[]
        for x in range(x0,x1+1):
            ys=np.where(seg[:,x])[0]
            if len(ys):tops.append(ys[0]);xs.append(x)
        if len(xs)<50:continue
        tops=np.array(tops,float);xs=np.array(xs,float)
        k=max(3,(len(tops)//40)|1);half=k//2
        sm=np.array([np.median(tops[max(0,i-half):i+half+1]) for i in range(len(tops))])
        A=np.polyfit(xs,sm,1)
        out.append(((y0+y1)/2.0,A[0]))
    return out,w,h

def estimate_field(gray, gain=1.0, cap=0.08):
    feats,w,h=measure_slopes(gray)
    if len(feats)<4:return None,feats
    yc=np.array([f[0] for f in feats]); s=np.array([f[1] for f in feats])
    # robust: clip to median±3*mad
    med=np.median(s); mad=np.median(np.abs(s-med))*1.4826+1e-6
    s=np.clip(s,med-3*mad,med+3*mad)
    # smooth over row index (3-tap)
    s=np.convolve(np.pad(s,1,mode='edge'),[0.25,0.5,0.25],mode='valid')
    s=np.clip(s,-cap,cap)*gain
    sy=np.interp(np.arange(h),yc,s)
    x=np.arange(w,dtype=np.float32); xmid=w/2.0
    field=sy[:,None]*(x[None,:]-xmid)
    return field.astype(np.float32),feats

def apply_field(gray,field):
    h,w=gray.shape[:2]
    xs,ys=np.meshgrid(np.arange(w,dtype=np.float32),np.arange(h,dtype=np.float32))
    return cv2.remap(gray,xs,ys+field,cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE)

def slopes_after(gray):
    f,w,h=measure_slopes(gray)
    return f

if __name__=='__main__':
    src=sys.argv[1]
    gain=float(next((a.split('=')[1] for a in sys.argv if a.startswith('--gain=')),'1.0'))
    g=cv2.imread(src,0)
    before=slopes_after(g)
    field,feats=estimate_field(g,gain=gain)
    out=apply_field(g,field)
    after=slopes_after(out)
    print('===',os.path.basename(src),'gain',gain,'nBefore',len(before),'nAfter',len(after))
    print(' before slopes:',[round(s,4) for _,s in before])
    print(' after  slopes:',[round(s,4) for _,s in after])
    print(' before spread=%.4f after spread=%.4f'%(np.std([s for _,s in before]),np.std([s for _,s in after])))
    d=os.path.join(os.path.dirname(src),'_twist_%s_g%.2f.png'%(os.path.basename(src).split('.')[0],gain))
    cv2.imwrite(d,out); print(' saved',d)
