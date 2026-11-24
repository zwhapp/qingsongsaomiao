import cv2, numpy as np
orig=cv2.imread("orig.jpg",0)
h,w=orig.shape
print("orig:",w,h)
_,ob=cv2.threshold(orig,128,255,cv2.THRESH_BINARY)
# warp approx: just take full top 12% of orig (no quad detected per detect.txt? check) 
top=int(h*0.12)
ncc,_,st,_=cv2.connectedComponentsWithStats((ob[:top]==0).astype(np.uint8),8)
specks=[tuple(st[i]) for i in range(1,ncc) if st[i][3]<=6 and st[i][2]>=40]
print("orig raw top-band flatWide specks:",len(specks))
