import cv2, numpy as np
img=cv2.imread("v70_p61_out.png",0); h,w=img.shape   # ink=black(0)
ink=(img==0).astype(np.uint8)*255
k=np.ones((3,3),np.uint8)
pre=cv2.erode(ink,k,iterations=1)  # 近似桥接前状态（erode=dilate on paper，可逆性讨论见下）
nlab,lab,stats,cn=cv2.connectedComponentsWithStats(pre,8)
lim=int(np.ceil(h*0.08))  # 320
big=max(range(1,nlab), key=lambda i: stats[i][4])
SPECK=[(283,66),(324,78),(416,105),(651,104),(344,125),(464,130),(269,142),(974,149),(336,151),(456,154),(80,166)]
sx=1.434; sy=1.438
# 真·桥接前 CC（erode 状态）里 speck ROI ±20px 内的命中 CC 形态明细
def detail(H,W,F):
    hits=[]
    for i in range(1,nlab):
        if i==big: continue
        x,y,ww,hh,a=stats[i]
        cx,cy=x+ww//2,y+hh//2
        near=any(abs(cx-int(ox*sx))<=20 and abs(cy-int(oy*sy))<=20 for ox,oy in SPECK)
        if near: hits.append((i,x,y,ww,hh,a,a/max(ww*hh,1)))
    return hits
print("=== 桥接前（erode）状态下 speck ROI±20 内所有小CC ===")
allhits=[]
for i in range(1,nlab):
    if i==big: continue
    x,y,ww,hh,a=stats[i]
    cx,cy=x+ww//2,y+hh//2
    near=any(abs(cx-int(ox*sx))<=20 and abs(cy-int(oy*sy))<=20 for ox,oy in SPECK)
    if near: allhits.append((int(x),int(y),int(ww),int(hh),int(a),round(a/max(ww*hh,1),2)))
allhits.sort(key=lambda t:t[1])
for t in allhits: print("  ",t)
print("count:",len(allhits),"area:",sum(t[4] for t in allhits))
# fill 分布：speck CC vs 邻近文字 CC
fills=[t[5] for t in allhits]
print("fill dist:",sorted(fills))
