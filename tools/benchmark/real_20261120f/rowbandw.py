"""行带判决（真机逻辑），作用于 v69/v70 两个文件，逐字节一致地复刻."""
import cv2, numpy as np, hashlib
def verdict(path):
    img=cv2.imread(path,0); h,w=img.shape
    ink=(img==0).astype(np.uint8)*255          # 墨=255
    rowInk=(ink>0).sum(1).astype(float)        # 每行墨像素数
    MIN=30.0; CAP=6; FRAC=0.12; TOPF=0.08
    scanLimit=min(h,int(np.ceil(h*TOPF)))
    y=0; bands=[]
    while y<scanLimit:
        while y<scanLimit and rowInk[y]<MIN: y+=1
        if y>=scanLimit: break
        e=y
        while e<scanLimit and rowInk[e]>=MIN: e+=1
        bH=e-y; avg=sum(rowInk[y:e])/((e-y)*w)
        ok=bH<=CAP and avg<=FRAC
        bands.append((y,e,bH,round(avg,4),"CLEAR" if ok else "STOP"))
        if not ok: break
        y=e
    print(path, hashlib.sha256(open(path,'rb').read()).hexdigest()[:10], "h",h,"w",w)
    for b in bands: print("   band",b)
for p in ["v69_p61_out.png","v70_p61_out.png"]: verdict(p)
