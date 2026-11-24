import cv2, numpy as np
img=cv2.imread("v70_p61_out.png",0); h,w=img.shape
ink=(img==0).astype(np.uint8)   # ink 1/0
rowInk=ink.sum(1).astype(float)
SPECK_INK_MIN=30.0; SPECK_TOP_FRAC=0.08; CAP=6; INKF=0.12
scanLimit=int(np.ceil(h*SPECK_TOP_FRAC))  # 320
y=0; bands=[]
while y<scanLimit:
    while y<scanLimit and rowInk[y]<SPECK_INK_MIN: y+=1
    if y>=scanLimit: break
    e=y
    while e<scanLimit and rowInk[e]>=SPECK_INK_MIN: e+=1
    bandH=e-y; avg=rowInk[y:e].mean()/w
    bands.append((y,e,bandH,round(avg,4),"CLEAR" if (bandH<=CAP and avg<=INKF) else "STOP"))
    if bands[-1][4]=="STOP": break
    y=e
for b in bands: print(b)
# 也打印前 320 行 rowInk 每 10 行的最大值分布，看结构
print("rowInk[0:60]:",rowInk[:60].astype(int).tolist())
print("rows>=30 count in [0,320):",int((rowInk[:scanLimit]>=SPECK_INK_MIN).sum()))
