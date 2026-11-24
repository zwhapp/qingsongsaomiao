import cv2, numpy as np
img=cv2.imread("v70_p61_out.png",0); h,w=img.shape   # ink=black(0)
ink=(img==0).astype(np.uint8)*255
k=np.ones((3,3),np.uint8)
pre=cv2.erode(ink,k,iterations=1)  # ≈ removeSpeckleRows 输入（真实链路里 speck 在此状态存在）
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
def metrics(fin):
    r=sum(int((fin[max(int(oy*sy)-20,0):int(oy*sy)+20, max(int(ox*sx)-20,0):int(ox*sx)+20]==255).sum()) for ox,oy in SPECK)
    tb=int((fin[:lim]==255).sum())
    return r,tb
base=bridge(pre); rb,tbb=metrics(base)
print(f"基线(no filter): 残墨={rb} 顶带={tbb}")
def runA(H,W,F,excludeBig=True):
    m=pre.copy(); sel=[]
    for i in range(1,nlab):
        if excludeBig and i==big: continue
        x,y,ww,hh,a=stats[i]
        if y<lim and hh<=H and ww>=W and a/max(ww*hh,1)<=F:
            m[y:y+hh,x:x+ww]=0; sel.append(i)
    fin=bridge(m); r,tb=metrics(fin)
    b0=int((base[400:]==255).sum()); b1=int((fin[400:]==255).sum())
    return len(sel),r,tb,b0-b1,fin
def runB(H,W,F):
    # 方案B：桥接后，在 fin 上清命中 CC（排除大CC）——等价于 v70 失败场景的变体
    m=base.copy()
    nl,lb,st,_=cv2.connectedComponentsWithStats(m,8)
    big2=max(range(1,nl), key=lambda i: st[i][4])
    sel=[]
    for i in range(1,nl):
        if i==big2: continue
        x,y,ww,hh,a=st[i]
        if y<lim and hh<=H and ww>=W and a/max(ww*hh,1)<=F:
            m[y:y+hh,x:x+ww]=0; sel.append(i)
    r,tb=metrics(m)  # 不再 bridge（桥接已在链内完成）
    return len(sel),r,tb
print("--- A: filter on pre (bridge前) ---")
for (H,W,F) in [(8,25,0.6),(10,25,0.6),(12,20,0.6),(14,15,0.7),(16,12,0.7),(99,12,0.7)]:
    s,r,tb,db,fin=runA(H,W,F)
    print(f"A H{H} W{W} F{F}: sel={s} 残墨={r}(-{rb-r}) 顶带={tb} bodyΔ={db}")
print("--- B: filter on post (bridge后, 排除大CC) ---")
for (H,W,F) in [(8,25,0.6),(10,25,0.6),(14,15,0.7)]:
    s,r,tb=runB(H,W,F)
    print(f"B H{H} W{W} F{F}: sel={s} 残墨={r} 顶带={tb}")
