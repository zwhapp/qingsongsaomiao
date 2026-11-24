import cv2, numpy as np
app=cv2.imread("v70_p61_out.png",0)
wps=cv2.imread("wps.jpg",0)
h,w=app.shape
# normalize to ink=255 arrays
_,ai=cv2.threshold(app,128,255,cv2.THRESH_BINARY_INV)   # app pure bw already, ink(黑)->255
wi=(wps<128).astype(np.uint8)*255                        # wps gray: 墨=暗->255
# resize wps ink to app dims
wir=cv2.resize(wi,(w,h),cv2.INTER_AREA)
top=int(h*0.12)
bandA=ai[:top]; bandW=wir[:top]
ncc,lab,st,_=cv2.connectedComponentsWithStats((bandA>0).astype(np.uint8),8)
specks=[]; real=[]
for i in range(1,ncc):
    x,y,ww,hh,area=st[i]
    if hh<=6 and ww>=40:
        # overlap with wps ink in same bbox (dilated a bit)
        roiW=bandW[max(0,y-3):y+hh+3, max(0,x-3):x+ww+3]
        frac=(roiW>0).mean() if roiW.size else 0.0
        specks.append((x,y,ww,hh,area,round(frac,3)))
    elif area>=50:
        real.append((x,y,ww,hh,area))
print("app top-band flatWide CCs:",len(specks))
for s in specks[:20]: print("  ",s)
print("textish CCs:",len(real))
# also check the reverse: rows where wps has ink but app doesn't (missed content)
ra=(bandA>0).sum(1); rw=(bandW>0).sum(1)
missing=[y for y in range(top) if rw[y]>w*0.02 and ra[y]==0]
print("wps-dense rows with no app ink:",len(missing), missing[:30])
