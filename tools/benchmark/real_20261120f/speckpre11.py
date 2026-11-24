import cv2, numpy as np
img=cv2.imread("v70_p61_out.png",0); h,w=img.shape   # ink=black(0)
ink=(img==0).astype(np.uint8)*255
k=np.ones((3,3),np.uint8)
pre=cv2.erode(ink,k,iterations=1)  # 近似桥接前状态（小 speck 可能已缩）
nlab,lab,stats,cn=cv2.connectedComponentsWithStats(pre,8)
lim=int(np.ceil(h*0.08))  # 320
big=max(range(1,nlab), key=lambda i: stats[i][4])
SPECK=[(283,66),(324,78),(416,105),(651,104),(344,125),(464,130),(269,142),(974,149),(336,151),(456,154),(80,166)]
sx=1.434; sy=1.438
def bridge(m):
    br=cv2.dilate(m,k,iterations=1)
    nl,lb,st,_=cv2.connectedComponentsWithStats(br,8)
    keep=np.zeros(nl,bool)
    for i in range(1,nl): keep[i]= st[i][4]>=4
    return np.where(keep[lb],255,0).astype(np.uint8)  # ink=255
def evaluate(H,W,F):
    m=pre.copy(); sel=[]
    for i in range(1,nlab):
        if i==big: continue
        x,y,ww,hh,a=stats[i]
        if y<lim and hh<=H and ww>=W and a/max(ww*hh,1)<=F:
            m[y:y+hh,x:x+ww]=0; sel.append(i)
    fin=bridge(m)
    resid=sum(int((fin[max(int(oy*sy)-20,0):int(oy*sy)+20, max(int(ox*sx)-20,0):int(ox*sx)+20]==255).sum()) for ox,oy in SPECK)
    topband=int((fin[:lim]==255).sum())
    # 正文误删度量：y>=400 墨像素变化
    b0=int((bridge(pre)[400:]==255).sum()); b1=int((fin[400:]==255).sum())
    # CC 数量变化（正文区）
    return len(sel),resid,topband,b0-b1
# 目标：找规则使 speck ROI 残墨最小，body 误删=0，且灰底表头不被清
for (H,W,F) in [(8,25,0.6),(10,25,0.6),(10,25,0.7),(12,20,0.6),(12,20,0.7),(14,15,0.7),(16,12,0.7)]:
    c,r,tb,db=evaluate(H,W,F)
    print(f"H{H} W{W} F{F}: cleared={c} 残墨={r} 顶带墨={tb} bodyΔ={db}")
