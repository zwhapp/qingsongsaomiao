import cv2, numpy as np
img=cv2.imread("v70_p61_out.png",0); h,w=img.shape   # ink=black(0)
ink=(img==0).astype(np.uint8)*255
nlab,lab,stats,cn=cv2.connectedComponentsWithStats(ink,8)
# 大CC = 最大面积 CC（y<320）
big=max(range(1,nlab), key=lambda i: stats[i][4])
bx,by,bw,bh,ba=stats[big]
print("giant bbox:",[int(v) for v in stats[big][:5]])
SPECK=[(283,66),(324,78),(416,105),(651,104),(344,125),(464,130),(269,142),(974,149),(336,151),(456,154),(80,166)]
sx=1.434; sy=1.438
# 逐 speck ROI：非大CC墨像素的形态（独立小CC）+ 大CC在该ROI内的"突出高度"
for (ox,oy) in SPECK:
    x=int(ox*sx); y=int(oy*sy)
    X0,X1=max(x-25,0),min(x+25,w); Y0,Y1=max(y-25,0),min(y+25,h)
    roi=ink[Y0:Y1,X0:X1]
    rl=np.unique(lab[Y0:Y1,X0:X1])
    smalls=[int(v) for v in rl if v!=big and v!=0]
    ssum=sum(int((lab[Y0:Y1,X0:X1]==v).sum()) for v in smalls)
    # 大CC突出：该列范围内大CC最低行 vs 周边大CC最低行（背景基线）
    print(f"speck({ox},{oy}) out=({x},{y}) indepInk={ssum} nIndep={len(smalls)}")
