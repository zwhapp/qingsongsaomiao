import cv2, numpy as np
for f in ["orig.jpg","p61.jpg"]:
    img=cv2.imread(f,0)
    _,bw=cv2.threshold(img,128,255,cv2.THRESH_BINARY)
    h,w=bw.shape; top=int(h*0.12)
    ncc,_,st,_=cv2.connectedComponentsWithStats((bw[:top]==0).astype(np.uint8),8)
    sp=[(st[i][0],st[i][1],st[i][2],st[i][3],st[i][4]) for i in range(1,ncc) if st[i][3]<=6 and st[i][2]>=40]
    print(f,len(sp),"specks")
    for s in sp: print("   ",s)
