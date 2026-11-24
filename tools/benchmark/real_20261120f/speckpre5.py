import cv2, numpy as np
img=cv2.imread("v70_p61_out.png",0); h,w=img.shape   # ink=black(0)
ink=(img==0).astype(np.uint8)*255
k=np.ones((3,3),np.uint8)
pre=cv2.erode(ink,k,iterations=1)  # 近似 removeSpeckleRows 输入（桥接前）状态
nlab,lab,stats,cn=cv2.connectedComponentsWithStats(pre,8)
lim=int(np.ceil(h*0.08))  # 320
# 逐 CC 形态直方图，看分离度
rows=[]
for i in range(1,nlab):
    x,y,ww,hh,a=stats[i]
    if y<lim: rows.append((hh,ww,a/max(ww*hh,1),a,y,x))
rows.sort()
import collections
print("top-band CC count:",len(rows),"total ink:",sum(r[3] for r in rows))
# 按 fill/height 分桶看分布
for hband in [(0,5),(5,9),(9,13),(13,20),(20,40),(40,80),(80,1000)]:
    sel=[r for r in rows if hband[0]<=r[0]<hband[1]]
    if not sel: continue
    fills=[r[2] for r in sel]
    print(f"h {hband}: n={len(sel)} ink={sum(r[3] for r in sel)} fillP50={np.median(fills):.2f} P90={np.quantile(fills,0.9):.2f}")
