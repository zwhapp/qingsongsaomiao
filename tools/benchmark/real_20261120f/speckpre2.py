import cv2, numpy as np
img=cv2.imread("v70_p61_out.png",0); h,w=img.shape   # ink=black(0)
ink=(img==0).astype(np.uint8)*255
k=np.ones((3,3),np.uint8)
pre=cv2.erode(ink,k,iterations=1)   # 近似 removeSpeckleRows 输入状态（桥接前）
SPECK=[(283,66),(324,78),(416,105),(651,104),(344,125),(464,130),(269,142),(974,149),(336,151),(456,154),(80,166)]
sx=1.434; sy=1.438  # orig->out scale (from prior session)
def apply(m,H,W,F):
    m=m.copy()
    nlab,lab,stats,cn=cv2.connectedComponentsWithStats(m,8)
    cleared=0; area=0
    for i in range(1,nlab):
        x,y,ww,hh,a=stats[i]
        if y<H and hh<=H and ww>=W and a/max(ww*hh,1)<=F:
            pass
    # rule uses scanLimit = ceil(h*0.08)=320 for h=4000
    lim=int(np.ceil(h*0.08))
    sel=[i for i in range(1,nlab) if stats[i][1]<lim and stats[i][3]<=H and stats[i][2]>=W and stats[i][4]/max(stats[i][2]*stats[i][3],1)<=F]
    for i in sel:
        x,y,ww,hh,a=stats[i]
        m[y:y+hh,x:x+ww]=0
        cleared+=1; area+=a
    return m,cleared,area
# body selectivity check (y>=320): count CCs matching rule there
def bodyHits(m,H,W,F):
    nlab,lab,stats,cn=cv2.connectedComponentsWithStats(m,8)
    lim=int(np.ceil(h*0.08))
    c=0
    for i in range(1,nlab):
        x,y,ww,hh,a=stats[i]
        if y>=lim and hh<=H and ww>=W and a/max(ww*hh,1)<=F: c+=1
    return c
for (H,W,F) in [(8,25,0.6),(10,25,0.6),(10,20,0.6),(12,20,0.7)]:
    m,c,a=apply(pre,H,W,F)
    # speck ROI check: 40x40 box around each scaled coord
    resid=0; clean=0
    for (ox,oy) in SPECK:
        x=int(ox*sx); y=int(oy*sy)
        box=m[max(y-20,0):y+20, max(x-20,0):x+20]
        r=int((box==255).sum())
        resid+=r
        if r==0: clean+=1
    print(f"H{H} W{W} F{F}: pre-cleared={c} area={a} speckROI残墨={resid} 全净={clean}/11 bodyHits={bodyHits(pre,H,W,F)}")
    # then apply bridge-close emulation on OUT (dilate ink k3 + CC>=4 keep) and re-count residual in full-page top band
    outink=(m==255).astype(np.uint8)*255
    br=cv2.dilate(outink,k,iterations=1)
    nlab,lab,stats,cn=cv2.connectedComponentsWithStats(br,8)
    keep=np.zeros(nlab,bool); keep[0]=False
    for i in range(1,nlab):
        keep[i]= stats[i][4]>=4
    fin=np.where(keep[lab],255,0).astype(np.uint8)
    cv2.imwrite(f"simv71_H{H}W{W}F{F}.png", 255-fin)  # ink=black output like app
    resid2=0; clean2=0
    for (ox,oy) in SPECK:
        x=int(ox*sx); y=int(oy*sy)
        box=fin[max(y-20,0):y+20, max(x-20,0):x+20]
        r=int((box==255).sum()); resid2+=r
        if r==0: clean2+=1
    topband=int((fin[:320]==255).sum())
    print(f"   after-bridge: speckROI残墨={resid2} 全净={clean2}/11 顶带总墨={topband}")
