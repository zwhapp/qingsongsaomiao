"""诊断 v70 乱纹残留：前 320 行内宽扁 CC 的形态分布，为新判据标定."""
import cv2, numpy as np
img=cv2.imread("v70_p61_out.png",0); h,w=img.shape
band=(img[:320]==0).astype(np.uint8)
ncc,lab,st,_=cv2.connectedComponentsWithStats(band,8)
cands=[]
for i in range(1,ncc):
    x,y,ww,hh,a=[int(v) for v in st[i]]
    if hh<=10 and ww>=25:
        cands.append((x,y,ww,hh,a,a/max(1,ww*hh)))
cands.sort(key=lambda t:t[1])
for c in cands: print(c)
print("count:",len(cands))
