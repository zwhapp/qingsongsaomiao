import cv2, numpy as np
img=cv2.imread("v70_p61_out.png",0); h,w=img.shape   # ink=black(0)
# 剥离桥接：对墨(255)做 erode k3 近似 undo dilate（桥接=dilate on ink）
ink=(img==0).astype(np.uint8)*255
k=np.ones((3,3),np.uint8)
pre=cv2.erode(ink,k,iterations=1)   # 近似 bridge-close 之前的状态
# 也做 conservative: erode then 保留原（speck small -> vanish）
for name,m in [("eroded",pre),("raw",ink)]:
    nlab,lab,stats,cn=cv2.connectedComponentsWithStats(m,8)
    specks=[]
    for i in range(1,nlab):
        x,y,ww,hh,a=stats[i]
        if y<320 and hh<=8 and ww>=25 and a/max(ww*hh,1)<=0.6:
            specks.append((x,y,ww,hh,a))
    tot=sum(s[4] for s in specks)
    print(f"{name}: topCC={len(specks)} area={tot}")
    for s in sorted(specks)[:20]: print("  ",s)
