"""大CC竖开方案命中诊断：逐 speck 标定位置看清除率，并可视化清除区域."""
import cv2, numpy as np
img=cv2.imread("v70_p61_out.png",0); h,w=img.shape   # ink=black(0)
ink=(img==0).astype(np.uint8)*255
nlab,lab,stats,cn=cv2.connectedComponentsWithStats(ink,8)
big=max(range(1,nlab), key=lambda i: stats[i][4])
mask=(lab==big).astype(np.uint8)*255
SPECK=[(283,66,40,5),(324,78,73,6),(416,105,67,6),(651,104,47,6),(344,125,55,5),
 (464,130,40,5),(269,142,45,6),(974,149,44,5),(336,151,56,5),(456,154,50,6),(80,166,43,6)]
orig=cv2.imread("orig.jpg",0); ow,oh=orig.shape; sx=w/ow; sy=h/oh
def apply(T):
    vk=np.ones((T+1,1),np.uint8)
    opened=cv2.morphologyEx(mask,cv2.MORPH_OPEN,vk)
    return mask-opened  # 清除的突出墨
for T in [6,10]:
    diff=apply(T)
    tot=0; gone=0; det=[]
    for (x,y,w2,h2) in SPECK:
        X,Y=int(x*sx),int(y*sy); Ws,Hs=int(w2*sx)+1,int(h2*sy)+1
        c=(diff[Y:Y+Hs,X:X+Ws]>0).sum()   # 该位置被清除的墨
        det.append(c)
    print(f"T={T} per-speck cleared px:",det,"total speck-region cleared:",sum(det))
