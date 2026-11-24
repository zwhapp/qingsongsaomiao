"""复刻 bridge-close(3x3 MORPH_CLOSE on ink) + removeSmallComponents 之后的状态，再跑行带判决."""
import cv2, numpy as np
def chain(path):
    img=cv2.imread(path,0); h,w=img.shape
    # out: ink=black(0)
    bridgeInk=255-img                      # ink=255
    k3=np.ones((3,3),np.uint8)
    bridgeInk=cv2.morphologyEx(bridgeInk,cv2.MORPH_CLOSE,k3)   # 墨内微隙桥接（app: close on ink mask）
    ncc,lab,st,_=cv2.connectedComponentsWithStats((bridgeInk>0).astype(np.uint8),8)
    BIN_MIN_AREA=6
    for i in range(1,ncc):
        if st[i][4]<BIN_MIN_AREA: lab[lab==i]=0
    out=np.where(lab>0,0,255).astype(np.uint8)   # ink=black
    return out,h,w
out,h,w=chain("v70_p61_out.png")  # NOTE: real v70 already HAS bridge applied; this re-applies harmlessly (idempotent-ish)
# 直接判决 on real file（真机已含 speckle 步骤位置）——先看真机 out 的行带
img=cv2.imread("v70_p61_out.png",0)
ink=(img==0).astype(np.uint8)*255
rowInk=(ink>0).sum(1).astype(float)
MIN=30.0; scanLimit=int(np.ceil(h*0.08))
y=0; bands=[]
while y<scanLimit:
    while y<scanLimit and rowInk[y]<MIN: y+=1
    if y>=scanLimit: break
    e=y
    while e<scanLimit and rowInk[e]>=MIN: e+=1
    bH=e-y; avg=rowInk[y:e].mean()/w
    bands.append((y,e,bH,round(avg,4),"CLEAR" if (bH<=6 and avg<=0.12) else "STOP"))
    if bands[-1][4]=="STOP": break
    y=e
print("REAL v70 out first-band verdict:",bands)
# 用 MIN=8 更敏感地找带（诊断乱纹带位置）
y=0; bands2=[]; MIN2=8.0
while y<scanLimit:
    while y<scanLimit and rowInk[y]<MIN2: y+=1
    if y>=scanLimit: break
    e=y
    while e<scanLimit and rowInk[e]>=MIN2: e+=1
    bH=e-y; avg=rowInk[y:e].mean()/w
    bands2.append((y,e,bH,round(avg,4),"CLEAR" if (bH<=6 and avg<=0.12) else "STOP"))
    print("  band",bands2[-1])
    if bands2[-1][4]=="STOP": break
    y=e
