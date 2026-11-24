import cv2, numpy as np
S0, S1 = 0.0754, -0.1789

def apply_linear(gray, s0, s1):
    h, w = gray.shape
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    r = yy / (h - 1.0)
    dy = np.clip((s0 + s1 * r) * (xx - w / 2.0), -h * 0.12, h * 0.12)
    mapy = np.clip(yy + dy, 0, h - 1).astype(np.float32)
    return cv2.remap(gray, xx, mapy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)

def band_slopes_all(gray):
    h, w = gray.shape
    bin_ = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                 cv2.THRESH_BINARY_INV, 31, 10).astype(np.float32)
    rowink = bin_.sum(1)
    thr = max(rowink.mean() * 0.5, 1.0) if rowink.mean() > 0 else 1.0
    rows = np.where(rowink > thr)[0]
    bands=[]
    if len(rows):
        s=rows[0]; p=rows[0]
        for r_ in rows[1:]:
            if r_-p<=2: p=r_
            else: bands.append((s,p)); s=r_; p=r_
        bands.append((s,p))
    out=[]
    for (b0,b1) in bands:
        bh=b1-b0+1
        if bh<8: continue
        band=bin_[b0:b1+1,:]
        colink=band.sum(0)
        xs=np.where(colink>0)[0]
        if len(xs)<int(w*0.4): continue
        ys=(band*np.arange(bh).reshape(-1,1)).sum(0)[xs]/colink[xs]
        if len(xs)<20: continue
        slope=np.polyfit(xs.astype(float),ys.astype(float),1)[0]
        out.append(((b0+b1)/2.0/h, slope))
    return out

def med(s):
    s=[x for x in s if abs(x)<0.5]
    return np.median(s) if s else float('nan')

gray=cv2.imread('fp_current_dwgray.png',0)
wps=cv2.resize(cv2.imread('wps_work.png',0),(1200,666),interpolation=cv2.INTER_AREA)
raw=band_slopes_all(gray)
print('RAW per-band:', [(round(y,3),round(s,4)) for y,s in raw])
for gain in [1.0, 1.2, 1.4, 1.6]:
    out=apply_linear(gray,S0*gain,S1*gain)
    sl=band_slopes_all(out)
    up=[s for y,s in sl if 0.15<y<0.45]; dn=[s for y,s in sl if y>0.6]
    print('gain=%.1f upper-med=%+.4f(n=%d) lower-med=%+.4f(n=%d)'%(gain,med(up),len(up),med(dn),len(dn)))
slw=band_slopes_all(wps)
upw=[s for y,s in slw if 0.15<y<0.45]; dnw=[s for y,s in slw if y>0.6]
print('WPS   upper-med=%+.4f(n=%d) lower-med=%+.4f(n=%d)'%(med(upw),len(upw),med(dnw),len(dnw)))
