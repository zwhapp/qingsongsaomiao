import cv2, numpy as np
img=cv2.imread("v70_p61_out.png",0); h,w=img.shape   # ink=black(0)
ink=(img==0).astype(np.uint8)*255
k=np.ones((3,3),np.uint8)
pre=cv2.erode(ink,k,iterations=1)  # 近似 removeSpeckleRows 输入（桥接前）
nlab,lab,stats,cn=cv2.connectedComponentsWithStats(pre,8)
lim=int(np.ceil(h*0.08))  # 320
big=max(range(1,nlab), key=lambda i: stats[i][4])
SPECK=[(283,66),(324,78),(416,105),(651,104),(344,125),(464,130),(269,142),(974,149),(336,151),(456,154),(80,166)]
sx=1.434; sy=1.438
# 列出所有命中规则的小CC，并标注是否落在 speck ROI（±25px）内
def sweep(H,W,F):
    sel=[]
    for i in range(1,nlab):
        if i==big: continue
        x,y,ww,hh,a=stats[i]
        if y<lim and hh<=H and ww>=W and a/max(ww*hh,1)<=F:
            cx,cy=x+ww//2,y+hh//2
            innear=any(abs(cx-int(ox*sx))<=25 and abs(cy-int(oy*sy))<=25 for ox,oy in SPECK)
            sel.append((i,x,y,ww,hh,a,innear))
    return sel
for (H,W,F) in [(8,25,0.6),(10,25,0.6),(12,20,0.6),(14,15,0.7),(16,12,0.7)]:
    sel=sweep(H,W,F)
    near=sum(1 for s in sel if s[6]); na=sum(s[5] for s in sel if s[6])
    tot=len(sel); area=sum(s[5] for s in sel)
    # body selectivity (y>=lim, 排除 speck 区): count & area
    body=[s for s in range(1,nlab) if s!=big and stats[s][1]>=lim and stats[s][3]<=H and stats[s][2]>=W and stats[s][4]/max(stats[s][2]*stats[s][3],1)<=F]
    print(f"H{H} W{W} F{F}: topSel={tot} area={area} speckROI内={near}/{na}px bodyHits={len(body)}")
