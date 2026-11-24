import cv2, numpy as np
def bands(path):
    img=cv2.imread(path,0); h,w=img.shape
    ink=(img==0).astype(np.uint8)   # 墨=黑(0)->1
    rowInk=ink.sum(1).astype(float)
    MIN=30.0; CAP=6; FRAC=0.12; TOP=0.08
    scanLimit=int(np.ceil(h*TOP))
    y=0; out=[]
    while y<scanLimit:
        while y<scanLimit and rowInk[y]<MIN: y+=1
        if y>=scanLimit: break
        e=y
        while e<scanLimit and rowInk[e]>=MIN: e+=1
        bH=e-y; avg=rowInk[y:e].mean()/w
        out.append((y,e,bH,round(avg,4),"CLEAR" if (bH<=CAP and avg<=FRAC) else "STOP"))
        if out[-1][4]=="STOP": break
        y=e
    print(path,"scanLimit",scanLimit,"w",w)
    for b in out: print("  band",b)
for p in ["v69_p61_out.png","v70_p61_out.png"]: bands(p)
import hashlib
print("md5:", [hashlib.sha256(open(p,'rb').read()).hexdigest()[:12] for p in ["v69_p61_out.png","v70_p61_out.png"]])
