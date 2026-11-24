import cv2, numpy as np
img=cv2.imread("v70_p61_out.png",0); h,w=img.shape   # ink=black(0)
ink=(img==0).astype(np.uint8)*255
nlab,lab,stats,cn=cv2.connectedComponentsWithStats(ink,8)
big=max(range(1,nlab), key=lambda i: stats[i][4])
SPECK=[(283,66),(324,78),(416,105),(651,104),(344,125),(464,130),(269,142),(974,149),(336,151),(456,154),(80,166)]
sx=1.434; sy=1.438
k=np.ones((3,3),np.uint8)
def bridge(m):  # m: ink=255
    br=cv2.dilate(m,k,iterations=1)
    nl,lb,st,_=cv2.connectedComponentsWithStats(br,8)
    keep=np.zeros(nl,bool)
    for i in range(1,nl): keep[i]= st[i][4]>=4
    return np.where(keep[lb],255,0).astype(np.uint8)  # ink=255
def baseline():
    br=cv2.dilate(ink,k,iterations=1)
    nl,lb,st,_=cv2.connectedComponentsWithStats(br,8)
    keep=np.zeros(nl,bool)
    for i in range(1,nl): keep[i]= st[i][4]>=4
    fin=np.where(keep[lb],255,0).astype(np.uint8)
    r=sum(int((fin[max(int(oy*sy)-20,0):int(oy*sy)+20, max(int(ox*sx)-20,0):int(ox*sx)+20]==255).sum()) for ox,oy in SPECK)
    tb=int((fin[:320]==255).sum())
    return fin,r,tb
_,rbase,tbbase=baseline()
print(f"v70 基线: speck残墨={rbase} 顶带墨={tbbase}")
# pre-bridge CC（erode 近似）里的规则命中 → 填回原状态再桥接，看净效果
pre=cv2.erode(ink,k,iterations=1)
nlabp,labp,statsp,_=cv2.connectedComponentsWithStats(pre,8)
bigp=max(range(1,nlabp), key=lambda i: statsp[i][4])
for (H,W,F) in [(10,25,0.6),(12,20,0.6),(14,15,0.7),(16,12,0.7)]:
    sel=[]
    for i in range(1,nlabp):
        if i==bigp: continue
        x,y,ww,hh,a=statsp[i]
        if y<320 and hh<=H and ww>=W and a/max(ww*hh,1)<=F: sel.append(i)
    # 填回：被清 CC 的像素在"原始"状态里是墨，桥接前它们存在——模拟真实链路时
    # removeSpeckleRows 输入=真实 pre（含 speck），我们只有 post。用 erode-CC 作代理：
    # 真实效果 = 这些 CC 区域及其 3x3 邻域被清（因为桥接会把它们周围连起来再删）
    m=pre.copy()
    for i in sel:
        x,y,ww,hh,a=statsp[i]
        region=m[max(y-1,0):y+hh+1, max(x-1,0):x+ww+1]
        region[:]=0
    fin=bridge(m)
    r=sum(int((fin[max(int(oy*sy)-20,0):int(oy*sy)+20, max(int(ox*sx)-20,0):int(ox*sx)+20]==255).sum()) for ox,oy in SPECK)
    tb=int((fin[:320]==255).sum())
    b0=int((bridge(pre)[400:]==255).sum()); b1=int((fin[400:]==255).sum())
    print(f"H{H} W{W} F{F}: sel={len(sel)} 残墨={r}(-{rbase-r}) 顶带墨={tb} bodyΔ={b0-b1}")
