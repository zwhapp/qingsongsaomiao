import cv2, numpy as np
img=cv2.imread("v70_p61_out.png",0); h,w=img.shape   # ink=black(0)
ink=(img==0).astype(np.uint8)*255
nlab,lab,stats,cn=cv2.connectedComponentsWithStats(ink,8)
# 大CC边界带：找出大CC bbox 的上下邻接小CC（桥接合并证据）
big=[i for i in range(1,nlab) if stats[i][4]>5000]
print("big CCs:", [(stats[i][1],stats[i][2],stats[i][3],stats[i][4]) for i in big][:6])
for i in big:
    x,y,ww,hh,a=stats[i]
    if y>=320: continue
    adj=[]
    for j in range(1,nlab):
        if j==i or stats[j][4]<4: continue
        xj,yj,wj,hj,aj=stats[j]
        # 紧邻大CC bbox（距离<=3px）
        near = (max(x-xj-wj,0)<=3 and max(xj-x-ww,0)<=3 and max(y-yj-hj,0)<=3 and max(yj-y-hh,0)<=3)
        if near: adj.append((xj,yj,wj,hj,aj))
    print(f"big bbox y={y} h={hh} w={ww}: neighbors={len(adj)}")
    for s in sorted(adj)[:15]: print("  ",s)
