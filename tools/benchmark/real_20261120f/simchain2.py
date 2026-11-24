"""在真机 dwgray(4000x2294) 上复刻链前半段，再跑 removeSpeckleRows 判决，与真机 out 对比."""
import cv2, numpy as np
BIN_K_STRONG=0.2; BIN_K_WEAK=0.22; BIN_MIN_AREA=6
SPECK_TOP_FRAC=0.08; SPECK_ROW_CAP=6; SPECK_LINE_H=24
SPECK_INK_MIN=30.0; SPECK_INK_MAX_FRAC=0.12
def sauvolaT(mean,std,k,R=128.0): return mean*(1-k)+mean*std*k/R
dw=cv2.imread("v70_p61_dwgray.png",0); h,w=dw.shape
print("dwgray:",w,h)
g32=dw.astype(np.float32); longest=max(h,w); win=min(201,max(15,longest//65)); ksize=win+(1 if win%2==0 else 0)
box=np.ones((ksize,ksize),np.float32)/(ksize*ksize)
mean=cv2.filter2D(g32,-1,box,borderType=cv2.BORDER_REFLECT_101)
sq=g32*g32; meanSq=cv2.filter2D(sq,-1,box,borderType=cv2.BORDER_REFLECT_101)
std=np.sqrt(np.maximum(meanSq-mean*mean,0))
tS=sauvolaT(mean,std,BIN_K_STRONG); tW=sauvolaT(mean,std,BIN_K_WEAK)
strong=(g32<tS).astype(np.uint8)*255; weak=(g32<tW).astype(np.uint8)*255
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
out=np.where(lab>0,0,255).astype(np.uint8)
dt=cv2.distanceTransform((lab>0).astype(np.uint8),cv2.DIST_L2,3); v=dt[dt>0]
strokeW=float(v.mean()*4) if v.size else 10.0
resK=min(6,max(3,longest//1000)); moireK=max(1,min(6,int(strokeW)-1))
print("strokeW:",round(strokeW,2),"moireK:",moireK,"h,w:",h,w)
if moireK>=3:
    ell=cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(moireK,moireK))
    out=cv2.morphologyEx(out,cv2.MORPH_OPEN,ell); out=cv2.morphologyEx(out,cv2.MORPH_CLOSE,ell)
# speckle sim (pre-clear snapshot)
pre=out.copy()
ink=(out==0).astype(np.uint8)*255; rowInk=ink.sum(1).astype(float)
scanLimit=min(h,int(np.ceil(h*SPECK_TOP_FRAC)))
f=600.0/longest if longest>600 else 1.0
small=cv2.resize(ink,(int(w*f),int(h*f)),interpolation=cv2.INTER_AREA) if f<1 else ink.copy()
_,small=cv2.threshold(small,127,255,cv2.THRESH_BINARY)
n3,_,s3,_=cv2.connectedComponentsWithStats((small>0).astype(np.uint8),8)
hs=[s3[i][3] for i in range(1,n3) if s3[i][4]>=6 and 3<=s3[i][3]<=SPECK_LINE_H]
lineH=max(sorted(hs)[len(hs)//2]/f,8.0) if len(hs)>=12 else float(SPECK_LINE_H)
rowCap=min(SPECK_ROW_CAP,lineH)
print("scanLimit:",scanLimit,"cand hs:",len(hs),"lineH:",round(lineH,2),"rowCap:",rowCap)
y=0; cleared=False; bands=[]
while y<scanLimit:
    while y<scanLimit and rowInk[y]<SPECK_INK_MIN: y+=1
    if y>=scanLimit: break
    e=y
    while e<scanLimit and rowInk[e]>=SPECK_INK_MIN: e+=1
    bandH=e-y; avgFrac=rowInk[y:e].mean()/w
    ok=bandH<=rowCap and avgFrac<=SPECK_INK_MAX_FRAC
    bands.append((y,e,bandH,round(avgFrac,4),"CLEAR" if ok else "STOP")); print("band",bands[-1])
    if not ok: break
    rowInk[y:e]=0.0; out[y:e,:]=255; cleared=True; y=e
def count(img):
    t=int(h*0.12); bb=(img[:t]==0).astype(np.uint8)
    n,_,s,_=cv2.connectedComponentsWithStats(bb,8)
    return sum(1 for i in range(1,n) if s[i][3]<=8 and s[i][2]>=30 and s[i][4]/max(1,s[i][2]*s[i][3])<0.6)
print("specks PRE:",count(pre),"POST(sim):",count(out))
cv2.imwrite("_sim_pre.png",pre); cv2.imwrite("_sim_post.png",out)
real=cv2.imread("v70_p61_out.png",0)
print("specks REAL v70 out:",count(real))
# diff sim-pre vs real (bridge close in app adds tiny changes)
d=(pre!=real).mean(); print("pre-vs-real diff frac:",round(d,5))
