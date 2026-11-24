#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""正统"逐行拉直"原型（可移植 Kotlin）：
1) 多尺度形态学连接字符成行带
2) 每个行带测左/右端墨迹中心 y -> 逐行斜率
3) 稳健拟合 k(y)（斜率关于 y 的曲线），只信任可信行带
4) 生成剪切场 dy = -k(y)*(x-mid)，限幅，作用全页
5) 视觉验证：正文行变平、标题/表格不误伤、字符无变形
"""
import cv2, numpy as np, os
D=os.path.dirname(os.path.abspath(__file__))
im=cv2.imread(os.path.join(D,'dump_p64_warped_before_rc.png'),cv2.IMREAD_GRAYSCALE)
Hh=1400
im=cv2.resize(im,(int(im.shape[1]*Hh/im.shape[0]),Hh),interpolation=cv2.INTER_AREA)
h,w=im.shape

def ink_mask(im):
    cl=cv2.createCLAHE(clipLimit=4.0,tileGridSize=(12,12)).apply(im)
    _,bw=cv2.threshold(cl,0,255,cv2.THRESH_BINARY_INV+cv2.THRESH_OTSU)
    return bw

def get_bands(bw):
    kw=max(9,w//80)
    hh=cv2.getStructuringElement(cv2.MORPH_RECT,(kw,1))
    r=cv2.morphologyEx(bw,cv2.MORPH_CLOSE,hh)
    r=cv2.morphologyEx(r,cv2.MORPH_CLOSE,cv2.getStructuringElement(cv2.MORPH_RECT,(1,3)))
    n,lab,stats,cent=cv2.connectedComponentsWithStats(r,8)
    bands=[]
    for i in range(1,n):
        x,y,ww,wh,area=stats[i]
        if ww>w*0.3 and 6<=wh<=55 and area>250:
            bands.append((y,y+wh,x,x+ww,area))
    return sorted(bands)

def band_slope(bw,band):
    y0,y1,x0,x1,area=band
    yy0=max(0,y0-5);yy1=min(h,y1+5)
    sub=bw[yy0:yy1,:]
    mass=sub.sum(0)
    cols=np.where(mass>0)[0];cols=cols[(cols>=x0)&(cols<=x1)]
    if len(cols)<40:return None
    ys=np.arange(yy0,yy1,dtype=float)
    cen=(sub[:,cols]*ys[:,None]).sum(0)/np.maximum(mass[cols],1e-6)
    xx=cols.astype(float)
    lo,hi=xx.min(),xx.max()
    L=xx<lo+0.28*(hi-lo);R=xx>lo+0.72*(hi-lo)
    if L.sum()<6 or R.sum()<6:return None
    xl,xr=np.median(xx[L]),np.median(xx[R])
    yl,yr=np.median(cen[L]),np.median(cen[R])
    return ((y0+y1)/2.0, (yr-yl)/(xr-xl), xl, xr, yl, yr)

def main():
    bw=ink_mask(im)
    bands=get_bands(bw)
    rows=[r for b in bands if (r:=band_slope(bw,b))]
    print('bands=%d rows=%d'%(len(bands),len(rows)))
    ys=np.array([r[0] for r in rows]);sl=np.array([r[1] for r in rows])
    print('\n ymid   斜率(px/px)  左x 右x  左y 右y')
    for r in rows:
        print('%5.0f   %+8.4f   %4.0f %4.0f  %5.0f %5.0f'%(r[0],r[1],r[2],r[3],r[4],r[5]))
    # 稳健拟合斜率 k(y)：二次多项式 + 一次剔离群
    order=np.argsort(ys);ys2=ys[order];sl2=sl[order]
    def fit(y,s,deg):
        return np.polyfit(y/h,s,deg)
    co=fit(ys2,sl2,2)
    resid=np.abs(sl2-np.polyval(co,ys2/h))
    keep=resid<np.median(resid)*2.5+0.5
    co=fit(ys2[keep],sl2[keep],2)
    print('\n拟合 k(y) 二次系数(归一化y):',np.round(co,3),' 保留',keep.sum(),'/',len(keep))
    # 生成场
    xc=w/2.0
    xx=np.arange(w,dtype=float)
    fy=np.polyval(co,np.arange(h)/h)  # 每行斜率 k(y)
    dy=np.zeros((h,w),np.float32)
    cap=h*0.025
    for y in range(h):
        d=-fy[y]*(xx-xc)
        dy[y,:]=np.clip(d,-cap,cap)
    mapx=np.tile(np.arange(w,dtype=np.float32),(h,1))
    mapy=np.arange(h,dtype=np.float32)[:,None]+dy
    mapy=np.clip(mapy,0,h-1).astype(np.float32)
    out=cv2.remap(im,mapx,mapy,cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE)
    cv2.imwrite(os.path.join(D,'line_straighten_out.png'),out)
    # 三方对比：原图 | 拉直 | WPS(同尺寸)
    wps=cv2.imread(os.path.join(D,'wps.jpg'),0)
    wps=cv2.resize(wps,(w,h),interpolation=cv2.INTER_AREA)
    ya,yb=int(h*0.42),h
    W=560
    rs=lambda x: cv2.resize(x[ya:yb,:],(W,int((yb-ya)*W/w)),interpolation=cv2.INTER_AREA)
    Hs=rs(im).shape[0]
    for n,x in [('orig',im),('straight',out),('wps',wps)]:
        cv2.imwrite(os.path.join(D,'ls_%s.png'%n),rs(x))
    imgs=[rs(im),rs(out),rs(wps)]
    sep=np.full((Hs,8),160,np.uint8)
    cmp=imgs[0]
    for x in imgs[1:]:cmp=np.hstack([cmp,sep,x])
    cv2.imwrite(os.path.join(D,'line_straighten_compare.png'),cmp)
    print('saved compare, k range [%.3f, %.3f]'%(fy.min(),fy.max()))

if __name__=='__main__':main()
