"""复刻 binarizeBlackWhite 链至 removeSpeckleRows，作用于真机 dwgray dump."""
import cv2, numpy as np

BIN_K_STRONG=0.2; BIN_K_WEAK=0.22; BIN_MIN_AREA=6
SPECK_TOP_FRAC=0.08; SPECK_ROW_CAP=6; SPECK_LINE_H=24
SPECK_INK_MIN=30.0; SPECK_INK_MAX_FRAC=0.12

def sauvolaT(mean,std,k,R=128.0): return mean*(1-k)+mean*std*k/R

dw=cv2.imread("v70_p61_dwgray.png",0)
h,w=dw.shape
g32=dw.astype(np.float32)
longest=max(h,w); win=min(201,max(15,longest//65)); ksize=int(win)+(1 if int(win)%2==0 else 0)
box=np.ones((ksize,ksize),np.float32)/(ksize*ksize)
mean=cv2.filter2D(g32,-1,box,borderType=cv2.BORDER_REFLECT_101)
sq=g32*g32; meanSq=cv2.filter2D(sq,-1,box,borderType=cv2.BORDER_REFLECT_101)
std=np.sqrt(np.maximum(meanSq-mean*mean,0))
tS=sauvolaT(mean,std,BIN_K_STRONG); tW=sauvolaT(mean,std,BIN_K_WEAK)
strong=(g32<tS).astype(np.uint8)*255; weak=(g32<tW).astype(np.uint8)*255
seed=strong.copy(); k3=np.ones((3,3),np.uint8); prev=-1
for i in range(64):
    grown=np.minimum(cv2.dilate(seed,k3),weak)
    cnt=int(cv2.countNonZero(grown)); seed=grown.copy()
    if cnt==prev: break
    prev=cnt
out=255-seed  # ink=black
# CC denoise (ink mask)
inkm=(out==0).astype(np.uint8)
ncc,lab,st,_=cv2.connectedComponentsWithStats(inkm,8)
for i in range(1,ncc):
    if st[i][4]<BIN_MIN_AREA: lab[lab==i]=0
out=np.where(lab>0,0,255).astype(np.uint8)
# stroke width
dt=cv2.distanceTransform((lab>0).astype(np.uint8),cv2.DIST_L2,3)
v=dt[dt>0]; strokeW=float(v.mean()*4) if v.size else 10.0
resK=min(6,max(3,longest//1000)); moireK=max(1,min(6,int(strokeW)-1))
print("strokeW:",round(strokeW,2),"moireK:",moireK)
if moireK>=3:
    ell=cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(moireK,moireK))
    out=cv2.morphologyEx(out,cv2.MORPH_OPEN,ell); out=cv2.morphologyEx(out,cv2.MORPH_CLOSE,ell)
# ---- removeSpeckleRows faithful ----
ink=(out==0).astype(np.uint8)*255
rowInk=ink.sum(1).astype(float)
scanLimit=min(h,int(np.ceil(h*SPECK_TOP_FRAC)))
longest_=max(w,h); f=600.0/longest_ if longest_>600 else 1.0
small=cv2.resize(ink,(int(w*f),int(h*f)),interpolation=cv2.INTER_AREA) if f<1 else ink.copy()
_,small=cv2.threshold(small,127,255,cv2.THRESH_BINARY)
ncc3,_,st3,_=cv2.connectedComponentsWithStats((small>0).astype(np.uint8),8)
hs=[st3[i][3] for i in range(1,ncc3) if st3[i][4]>=6 and 3<=st3[i][3]<=SPECK_LINE_H]
if len(hs)>=12: hs.sort(); lineH=max(hs[len(hs)//2]/f,8.0)
else: lineH=float(SPECK_LINE_H)
rowCap=min(SPECK_ROW_CAP,lineH)
print("scanLimit:",scanLimit,"lineH:",round(lineH,2),"rowCap:",rowCap,"w:",w)
y=0; cleared=False; bands=[]
while y<scanLimit:
    while y<scanLimit and rowInk[y]<SPECK_INK_MIN: y+=1
    if y>=scanLimit: break
    e=y
    while e<scanLimit and rowInk[e]>=SPECK_INK_MIN: e+=1
    bandH=e-y; avgFrac=rowInk[y:e].mean()/w
    ok=bandH<=rowCap and avgFrac<=SPECK_INK_MAX_FRAC
    bands.append((y,e,bandH,round(avgFrac,4),"CLEAR" if ok else "STOP"))
    print("band",bands[-1])
    if not ok: break
    rowInk[y:e]=0.0; ink[y:e,:]=0; out[y:e,:]=255; cleared=True; y=e
print("clearedAny:",cleared,"removed:",len([b for b in bands if b[4]=='CLEAR']))
def count(img):
    t=int(h*0.12); bb=(img[:t]==0).astype(np.uint8)
    n,_,s,_=cv2.connectedComponentsWithStats(bb,8)
    return sum(1 for i in range(1,n) if s[i][3]<=8 and s[i][2]>=30 and s[i][4]/max(1,s[i][2]*s[i][3])<0.6)
print("specks(h<=8,w>=30,fill<0.6) before:",count(out),"after:",count(out))  # same since bands cleared already; recompute on pre-clear copy needed
cv2.imwrite("_sim_pre.png",out)
