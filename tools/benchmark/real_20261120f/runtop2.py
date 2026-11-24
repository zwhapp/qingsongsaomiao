import cv2, numpy as np
img=cv2.imread("v70_p61_out.png",0); h,w=img.shape   # ink=black(0)
ink=(img==0).astype(np.uint8)*255                     # 墨=255
rowInk=(ink>0).sum(1).astype(float)
# 行带结构（阈值>=30），打印前 320 行的带列表 + 每带内 CC 形态
MIN=30.0; scanLimit=320
y=0; bands=[]
while y<scanLimit:
    while y<scanLimit and rowInk[y]<MIN: y+=1
    if y>=scanLimit: break
    e=y
    while e<scanLimit and rowInk[e]>=MIN: e+=1
    bands.append((y,e))
    y=e
print("num bands:",len(bands))
top=(ink[:scanLimit]>0).astype(np.uint8)
ncc,lab,st,_=cv2.connectedComponentsWithStats(top,8)
# CC 按带分组
bandid={}
for (b0,b1) in bands:
    ids=set(lab[b0:b1,:].reshape(-1).tolist())- {0}
    bandid[(b0,b1)]=sorted(ids)
print("first 12 bands & CC stats:")
for k,(b0,b1) in enumerate(bands[:12]):
    stats=[]
    for i in bandid[(b0,b1)]:
        x,y_,ww,hh,a=st[i]
        stats.append((int(x),int(y_),int(ww),int(hh),int(a)))
    # 该带墨占比
    frac=rowInk[b0:b1].mean()/w
    print(f"band#{k} y[{b0},{b1}) h={b1-b0} inkfrac={frac:.4f} nCC={len(stats)}")
    for s in stats[:6]: print("    ",s)
