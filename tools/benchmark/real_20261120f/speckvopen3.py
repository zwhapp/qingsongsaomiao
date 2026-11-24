"""竖开方案：对比清除区域与 orig 乱纹标定位置，看误伤/漏清."""
import cv2, numpy as np
img=cv2.imread("v70_p61_out.png",0); h,w=img.shape   # ink=black(0)
ink=(img==0).astype(np.uint8)*255
nlab,lab,stats,cn=cv2.connectedComponentsWithStats(ink,8)
big=max(range(1,nlab), key=lambda i: stats[i][4])
mask=(lab==big).astype(np.uint8)*255
vk=np.ones((7,1),np.uint8)  # T=6
opened=cv2.morphologyEx(mask,cv2.MORPH_OPEN,vk)
diff=mask-opened  # cleared protrusion ink
ys,xs=np.nonzero(diff>0)
print("cleared px:",len(ys),"y range",ys.min(),ys.max(),"x range",xs.min(),xs.max())
# cluster into CCs of diff
ncc,lab2,st,_=cv2.connectedComponentsWithStats((diff>0).astype(np.uint8),8)
comps=[]
for i in range(1,ncc):
    x,y,ww,hh,a=[int(v) for v in st[i]]
    if a>=3: comps.append((x,y,ww,hh,a))
comps.sort(key=lambda t:t[4],reverse=True)
print("diff CCs:",len(comps),"top15:")
for c in comps[:15]: print("  ",c)
