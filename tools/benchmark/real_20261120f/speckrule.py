"""新判据候选：前 SPECK_TOP_FRAC 内宽扁低填充 CC 清除。评估命中与误伤风险."""
import cv2, numpy as np
img=cv2.imread("v70_p61_out.png",0); h,w=img.shape   # ink=black(0)
band=(img[:int(h*0.08)]==0).astype(np.uint8)
ncc,lab,st,_=cv2.connectedComponentsWithStats(band,8)
# 正文行带位置参考：巨型 CC 的 y 分布（正文首行文字应在哪）
bigid=max(range(1,ncc),key=lambda i:st[i][4])
print("bigCC:",[int(v) for v in st[bigid]])
def apply(HMAX=8,WMIN=25,FMAX=0.6):
    rem=[]; area=0
    lab2=lab.copy()
    for i in range(1,ncc):
        x,y,ww,hh,a=[int(v) for v in st[i]]
        if hh<=HMAX and ww>=WMIN and a/max(1,ww*hh)<=FMAX:
            rem.append((x,y,ww,hh,a)); area+=a; lab2[lab==i]=0
    return rem,area,lab2
for HMAX,WMIN,FMAX in [(8,25,0.6),(7,30,0.7),(10,25,0.75)]:
    rem,area,lab2=apply(HMAX,WMIN,FMAX)
    print(f"HMAX{HMAX} WMIN{WMIN} FMAX{FMAX}: specks={len(rem)} area={area} ({area/ (w*int(h*0.08))*100:.3f}% of band)")
