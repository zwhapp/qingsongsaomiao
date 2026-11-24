import cv2, numpy as np
img=cv2.imread("v70_p61_out.png",0); h,w=img.shape   # ink=black(0)
ink=(img==0).astype(np.uint8)*255
nlab,lab,stats,cn=cv2.connectedComponentsWithStats(ink,8)
big=max(range(1,nlab), key=lambda i: stats[i][4])
SPECK=[(283,66),(324,78),(416,105),(651,104),(344,125),(464,130),(269,142),(974,149),(336,151),(456,154),(80,166)]
sx=1.434; sy=1.438
k=np.ones((3,3),np.uint8)
def bridge(m):  # m: ink=255 -> fin(ink=255) after close+CC>=4
    br=cv2.dilate(m,k,iterations=1)
    nl,lb,st,_=cv2.connectedComponentsWithStats(br,8)
    keep=np.zeros(nl,bool)
    for i in range(1,nl): keep[i]= st[i][4]>=4
    return np.where(keep[lb],255,0).astype(np.uint8)  # ink=255
def speckres(fin):
    r=sum(int((fin[max(int(oy*sy)-20,0):int(oy*sy)+20, max(int(ox*sx)-20,0):int(ox*sx)+20]==255).sum()) for ox,oy in SPECK)
    tb=int((fin[:320]==255).sum())
    return r,tb
# v70 基线（不处理）：直接桥接原状态？不——v70 out 已经是链末端。真实链路是 pre→speckle→bridge=final。
# final==v70out(近似)意味着 bridge(pre)=v70out。验证：
pre=cv2.erode(ink,k,iterations=1)   # erode(ink)=undo dilate，即 bridge 前的 ink（≈真实 pre）
finb=bridge(pre)
print("bridge(erode(out)) vs out 差异:", int((finb!=ink.astype(np.uint8)).sum()), "px")
r,tb=speckres(finb); print(f"v70基线(bridge(pre)): 残墨={r} 顶带={tb}")
# 方案A：CC-shape on pre（桥接前）——规则命中填白，再 bridge
nlabp,labp,statsp,_=cv2.connectedComponentsWithStats(pre,8)
bigp=max(range(1,nlabp), key=lambda i: statsp[i][4])
print("pre big CC bbox:",[int(v) for v in statsp[bigp][:5]])
best=[]
for (H,W,F) in [(8,25,0.6),(10,25,0.6),(12,20,0.6),(14,15,0.7),(16,12,0.7),(99,12,0.7)]:
    m=pre.copy(); sel=[]
    for i in range(1,nlabp):
        if i==bigp: continue
        x,y,ww,hh,a=statsp[i]
        if y<320 and hh<=H and ww>=W and a/max(ww*hh,1)<=F:
            m[y:y+hh,x:x+ww]=0; sel.append(i)
    fin=bridge(m); r,tb=speckres(fin)
    b0=int((finb[400:]==255).sum()); b1=int((fin[400:]==255).sum())
    print(f"A H{H} W{W} F{F}: sel={len(sel)} 残墨={r} 顶带={tb} bodyΔ={b0-b1}")
