"""把 orig 标定坐标映射到 out(2294x4000)，验证碎块是否存活，并模拟新判据效果."""
import cv2, numpy as np
orig=cv2.imread("orig.jpg",0); ow,oh=orig.shape   # 1600x2789
out=cv2.imread("v70_p61_out.png",0); W,H=out.shape # 2294x4000
sx=W/ow; sy=H/oh
specks_orig=[(283,66,40,5),(324,78,73,6),(416,105,67,6),(651,104,47,6),(344,125,55,5),
 (464,130,40,5),(269,142,45,6),(974,149,44,5),(336,151,56,5),(456,154,50,6),(80,166,43,6)]
band=(out[:480]==0).astype(np.uint8)
ncc,lab,st,_=cv2.connectedComponentsWithStats(band,8)
survives=0
for tup in specks_orig:
    x,y,w,h=tup
    X,Y,Ws,Hs=x*sx,y*sy,w*sx,h*sy
    best=None
    for i in range(1,ncc):
        cx,cy,cw,ch,ca=st[i]
        ix=max(0,min(cx+cw,X+Ws))-max(0,cx,X); iy=max(0,min(cy+ch,Y+Hs))-max(0,cy,Y)
        if ix>0 and iy>0:
            ov=ix*iy
            if best is None or ov>best[1]: best=(i,ov,tuple(int(v) for v in st[i]))
    if best:
        cx,cy,cw,ch,ca=st[best[0]]
        print(f"orig({x},{y},{w}x{h}) -> out CC ({cx},{cy},{cw}x{ch},area={ca}) ov={best[1]}")
        survives+=1
    else:
        print(f"orig({x},{y},{w}x{h}) -> GONE")
print("survive:",survives,"/",len(specks_orig))

SPECK_LINE_H=24
def newsim(img):
    h,w=img.shape; Hlim=int(h*0.12)
    ink=(img[:Hlim]==0).astype(np.uint8)
    ncc,lab,st,_=cv2.connectedComponentsWithStats(ink,8)
    sp=[]
    for i in range(1,ncc):
        x,y,ww,hh,a=st[i]
        if hh<=6 and ww>=25 and a/max(1,ww*hh)<0.55:
            sp.append((int(x),int(y),int(ww),int(hh),int(a)))
    return sp
sp=newsim(out)
print("CC-based speck candidates in v70 out:",len(sp))
for s in sp[:15]: print("  ",s)
