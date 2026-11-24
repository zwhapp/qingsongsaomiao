"""按真机链顺序：Sauvola+CC去噪(无moire无bridge) → 行带判决，看乱纹带是否可分离."""
import cv2, numpy as np
BIN_K_STRONG=0.2; BIN_K_WEAK=0.22; BIN_MIN_AREA=6
dw=cv2.imread("v70_p61_dwgray.png",cv2.IMREAD_GRAYSCALE); real=cv2.imread("v70_p61_out.png",0)
h,w=real.shape
if dw.shape!=(h,w): dw=cv2.resize(dw,(w,h),interpolation=cv2.INTER_AREA)
g32=dw.astype(np.float32); longest=max(h,w); win=min(201,max(15,longest//65)); ksize=win+(1 if win%2==0 else 0)
box=np.ones((ksize,ksize),np.float32)/(ksize*ksize)
mean=cv2.filter2D(g32,-1,box,borderType=cv2.BORDER_REFLECT_101)
sq=g32*g32; meanSq=cv2.filter2D(sq,-1,box,borderType=cv2.BORDER_REFLECT_101)
std=np.sqrt(np.maximum(meanSq-mean*mean,0))
def T(k,R=128.0): return mean*(1-k)+mean*std*k/R
strong=(g32<T(BIN_K_STRONG)).astype(np.uint8)*255; weak=(g32<T(BIN_K_WEAK)).astype(np.uint8)*255
seed=strong.copy(); k3=np.ones((3,3),np.uint8); prev=-1
for i in range(64):
    grown=np.minimum(cv2.dilate(seed,k3),weak); cnt=int(cv2.countNonZero(grown)); seed=grown.copy()
    if cnt==prev: break
    prev=cnt
out=255-seed
inkm=(out==0).astype(np.uint8)
ncc,lab,st_=cv2.connectedComponentsWithStats(inkm,8)[:3]
for i in range(1,ncc):
    if st_[i][4]<BIN_MIN_AREA: lab[lab==i]=0
out=np.where(lab>0,0,255).astype(np.uint8)   # ink=black
d=(out!=real); print("no-moire/no-bridge sim vs real diff:",int(d.sum()),round(d.mean(),5))
# 行带判决（真机 removeSpeckleRows 逻辑）
inkq=(out==0).astype(np.uint8); rowInk=inkq.sum(1).astype(float)
MIN=30.0; CAP=6; FRAC=0.12; TOPF=0.08
scanLimit=int(np.ceil(h*TOPF)); y=0; bands=[]
while y<scanLimit:
    while y<scanLimit and rowInk[y]<MIN: y+=1
    if y>=scanLimit: break
    e=y
    while e<scanLimit and rowInk[e]>=MIN: e+=1
    bH=e-y; avg=rowInk[y:e].mean()/w
    ok=bH<=CAP and avg<=FRAC
    bands.append((y,e,bH,round(avg,4),"CLEAR" if ok else "STOP"))
    print("band",bands[-1])
    if not ok: break
    rowInk[y:e]=0.0; y=e
cv2.imwrite("_sim_nom.png",out)
