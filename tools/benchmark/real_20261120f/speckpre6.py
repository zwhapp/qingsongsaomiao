import cv2, numpy as np
img=cv2.imread("v70_p61_out.png",0); h,w=img.shape   # ink=black(0)
ink=(img==0).astype(np.uint8)*255
k=np.ones((3,3),np.uint8)
pre=cv2.erode(ink,k,iterations=1)  # 近似桥接前状态（小 speck 可能已消失）
SPECK=[(283,66),(324,78),(416,105),(651,104),(344,125),(464,130),(269,142),(974,149),(336,151),(456,154),(80,166)]
sx=1.434; sy=1.438
nlab,lab,stats,cn=cv2.connectedComponentsWithStats(pre,8)
lim=int(np.ceil(h*0.08))
# 大CC = eroded 里的最大 CC（y<320）
big=max(range(1,nlab), key=lambda i: stats[i][4])
print("big bbox:",stats[big][:5].tolist())
def rule(i,H,W,F):
    x,y,ww,hh,a=stats[i]
    return y<lim and hh<=H and ww>=W and a/max(ww*hh,1)<=F
for (H,W,F) in [(8,25,0.6),(10,25,0.6),(12,20,0.6),(14,15,0.7),(99,15,0.7)]:
    sel=[i for i in range(1,nlab) if i!=big and rule(i,H,W,F)]
    m=pre.copy()
    for i in sel:
        x,y,ww,hh,a=stats[i]; m[y:y+hh,x:x+ww]=0
    # bridge emulate on cleared pre -> final ink
    br=cv2.dilate(m,k,iterations=1)
    nlab2,lab2,st2,_=cv2.connectedComponentsWithStats(br,8)
    keep=np.array([st2[i][4]>=4 if i>0 else False for i in range(nlab2)])
    fin=np.where(keep[lab2],255,0).astype(np.uint8)  # ink=255
    resid=0; clean=0; speckcleared=0
    for (ox,oy) in SPECK:
        x=int(ox*sx); y=int(oy*sy)
        box=fin[max(y-20,0):y+20,max(x-20,0):x+20]
        r=int((box==255).sum()); resid+=r
        if r<=10: clean+=1
    topband=int((fin[:lim]==255).sum())
    # body selectivity: CCs matching rule in y>=lim on pre
    bh=sum(1 for i in range(1,nlab) if stats[i][1]>=lim and rule(i,H,W,F))
    print(f"H{H} W{W} F{F}: cleared={len(sel)} area={sum(stats[i][4] for i in sel)} 残墨={resid} 近净={clean}/11 顶带墨={topband} bodyHits={bh}")
