"""v70 行带判决失败根因：乱纹与首行正文被墨桥连成单一行带（h=318, frac=0.215）。
诊断：前 320 行的 CC 结构，找出乱纹 CC 群与正文 CC 群的形态差异."""
import cv2, numpy as np
img=cv2.imread("v70_p61_out.png",0); h,w=img.shape   # ink=black(0)
ink=(img==0).astype(np.uint8)
band=ink[:320]
ncc,lab,st,_=cv2.connectedComponentsWithStats(band,8)
# 巨型 CC id (桥接后含正文+乱纹?)
big=[i for i in range(1,ncc) if st[i][4]>5000]
print("total CCs:",ncc-1,"bigCCs:",[(int(st[i][0]),int(st[i][1]),int(st[i][2]),int(st[i][3]),int(st[i][4])) for i in big])
# 独立碎块（不与大 CC 相连）：形态 h<=8,w>=25,fill<0.6
sols=[]
for i in range(1,ncc):
    x,y,ww,hh,a=st[i]
    if hh<=8 and ww>=25 and a/max(1,ww*hh)<0.6: sols.append((int(x),int(y),int(ww),int(hh),int(a)))
print("isolated flat specks:",len(sols))
for s in sols[:15]: print("  ",s)
# 乱纹是否已并入巨型 CC？看 y<80 区域里巨型 CC 的行分布
if big:
    i=big[0]; m=(lab==i)
    rows=np.where(m.any(1))[0]
    print("bigCC row span:",rows.min(),rows.max())
    # 巨型 CC 在 y<80 的每行墨宽与 fill
    for yy in range(0,80,8):
        xs=np.where(m[yy])[0]
        if len(xs): print("  y",yy,"npx",len(xs),"xrange",xs.min(),xs.max())
