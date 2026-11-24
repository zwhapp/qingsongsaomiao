"""复刻 removeSpeckleRows 的逐字节行扫描（ByteArray get），作用于真机 out."""
import cv2, numpy as np
img=cv2.imread("v70_p61_out.png",0)   # ink=black(0), paper=255
h,w=img.shape
# 真机链：binimg=out（墨=黑）。ink = bitwise_not → 墨=255
ink=(img!=255).astype(np.uint8)*255   # == (img==0) for pure bw; check purity
u=set(np.unique(img).tolist()); print("unique:",list(u)[:6])
ink=(img==0).astype(np.uint8)*255
rowInk=[int(ink[y].sum())//1 for y in range(h)]  # ink values 0/255 → count = sum/255; careful: use >0
# app: band[x]!=0 counts nonzero bytes → ink>0
rowInk=[int((ink[y]>0).sum()) for y in range(h)]
SPECK_TOP_FRAC=0.08; SPECK_ROW_CAP=6; SPECK_LINE_H=24; SPECK_INK_MIN=30.0; SPECK_INK_MAX_FRAC=0.12
scanLimit=min(h,int(np.ceil(h*SPECK_TOP_FRAC)))
# lineH via thumb CC (faithful)
longest=max(w,h); f=600.0/longest if longest>600 else 1.0
small=cv2.resize(ink,(int(w*f),int(h*f)),interpolation=cv2.INTER_AREA) if f<1 else ink.copy()
_,small=cv2.threshold(small,127,255,cv2.THRESH_BINARY)
ncc,lab,st,_=cv2.connectedComponentsWithStats((small>0).astype(np.uint8),8)
hs=[st[i][3] for i in range(1,ncc) if st[i][4]>=6 and 3<=st[i][3]<=SPECK_LINE_H]
if len(hs)>=12: hs.sort(); lineH=max(hs[len(hs)//2]/f,8.0)
else: lineH=float(SPECK_LINE_H)
rowCap=min(SPECK_ROW_CAP,lineH)
print("scanLimit:",scanLimit,"lineH:",round(lineH,2),"rowCap:",rowCap,"w:",w,"h:",h)
y=0; cleared=False; bands=[]
while y<scanLimit:
    while y<scanLimit and rowInk[y]<SPECK_INK_MIN: y+=1
    if y>=scanLimit: break
    e=y
    while e<scanLimit and rowInk[e]>=SPECK_INK_MIN: e+=1
    bandH=e-y; avg=sum(rowInk[y:e])/((e-y)*w)
    ok=bandH<=rowCap and avg<=SPECK_INK_MAX_FRAC
    bands.append((y,e,bandH,round(avg,4),"CLEAR" if ok else "STOP"))
    print("band",bands[-1])
    if not ok: break
    for k in range(y,e): rowInk[k]=0
    cleared=True; y=e
print("clearedAny:",cleared)
# 同时统计：若把 SPECK_INK_MIN 降到 8、CAP 提到 8 会怎样（诊断用）
