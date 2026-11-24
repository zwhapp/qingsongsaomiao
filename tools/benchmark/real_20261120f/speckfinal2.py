"""标定 CC 形态判据：命中乱纹、不误伤正文与灰底表头。用真机 out（乱纹已存活）."""
import cv2, numpy as np
img=cv2.imread("v70_p61_out.png",0); h,w=img.shape   # ink=black(0)
top=int(h*0.08)
band=(img[:top]==0).astype(np.uint8)
ncc,lab,st,_=cv2.connectedComponentsWithStats(band,8)
def run(HMAX,WMIN,FMAX):
    out=img.copy(); n=0; area=0
    for i in range(1,ncc):
        x,y,ww,hh,a=[int(v) for v in st[i]]
        if hh<=HMAX and ww>=WMIN and a/max(1,ww*hh)<=FMAX:
            out[y:y+hh,x:x+ww]=255; n+=1; area+=a
    return out,n,area
orig=cv2.imread("orig.jpg",0); ow,oh=orig.shape; sx=w/ow; sy=h/oh
specks_orig=[(283,66,40,5),(324,78,73,6),(416,105,67,6),(651,104,47,6),(344,125,55,5),
 (464,130,40,5),(269,142,45,6),(974,149,44,5),(336,151,56,5),(456,154,50,6),(80,166,43,6)]
def resid(out):
    tot=0; gone=0; detail=[]
    for tup in specks_orig:
        x,y,w2,h2=tup
        X,Y=int(x*sx),int(y*sy); Ws,Hs=int(w2*sx)+1,int(h2*sy)+1
        c=(out[Y:Y+Hs,X:X+Ws]==0).sum(); tot+=c
        if c==0: gone+=1
        detail.append(c)
    return tot,gone,detail
for HMAX,WMIN,FMAX in [(8,25,0.6),(10,25,0.7),(10,25,0.8),(12,25,0.9)]:
    out,n,area=run(HMAX,WMIN,FMAX); tot,gone,d=resid(out)
    print(f"H{HMAX} W{WMIN} F{FMAX}: cleared={n} area={area} speckROI残墨={tot} 全净={gone}/11")
