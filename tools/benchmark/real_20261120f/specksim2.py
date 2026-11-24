"""逐字复刻 removeSpeckleRows，输入 v70_p61_out.png（墨=黑），打印判决过程."""
import cv2, numpy as np
SPECK_TOP_FRAC=0.08; SPECK_ROW_CAP=6; SPECK_LINE_H=24
SPECK_INK_MIN=30.0; SPECK_INK_MAX_FRAC=0.12

binimg=cv2.imread("v70_p61_out.png",0)   # 墨=0(黑),背景=255
h,w=binimg.shape
ink=255-binimg                            # 墨=255
rowInk=(ink>0).sum(1).astype(float)
scanLimit=min(h,int(np.ceil(h*SPECK_TOP_FRAC)))
longest=max(w,h); f=600.0/longest if longest>600 else 1.0
small=cv2.resize(ink,(int(w*f),int(h*f)),interpolation=cv2.INTER_AREA) if f<1 else ink.copy()
_,small=cv2.threshold(small,127,255,cv2.THRESH_BINARY)
ncc,_,st,_=cv2.connectedComponentsWithStats(small,8)
hs=[st[i][3]/f for i in range(1,ncc) if st[i][4]>=6 and 3<=st[i][3]<=SPECK_LINE_H]
if len(hs)>=12: hs.sort(); lineH=max(hs[len(hs)//2]/f,8.0)
else: lineH=float(SPECK_LINE_H)
# 注意 app 里 lineH = max(median/f, 8)，median 已在 /f? 代码: hs.add(chh) 存的是缩略尺度，随后 lineH=hs[mid]/f。修正：
lineH_app = max(hs[len(hs)//2], 8.0*f)/f if len(hs)>=12 else float(SPECK_LINE_H)
print("ncc(thumb):",ncc-1,"cand hs:",len(hs),"lineH(app-faithful):",round(lineH_app,2))
rowCap=min(SPECK_ROW_CAP,lineH_app)
print("scanLimit:",scanLimit,"(h*0.08)","w:",w,"INK_MIN count needed:",SPECK_INK_MIN)
y=0; bands=[]
while y<scanLimit:
    while y<scanLimit and rowInk[y]<SPECK_INK_MIN: y+=1
    if y>=scanLimit: break
    yEnd=y
    while yEnd<scanLimit and rowInk[yEnd]>=SPECK_INK_MIN: yEnd+=1
    bandH=yEnd-y; avgFrac=rowInk[y:yEnd].mean()/w
    verdict="CLEAR" if (bandH<=rowCap and avgFrac<=SPECK_INK_MAX_FRAC) else "STOP"
    bands.append((y,yEnd,bandH,round(avgFrac,4),verdict))
    print("band",bands[-1])
    if verdict=="STOP": break
    y=yEnd
