import cv2, numpy as np
img=cv2.imread("v70_p61_out.png",0); h,w=img.shape   # ink=black(0)
ink=(img==0).astype(np.uint8)*255
nlab,lab,stats,cn=cv2.connectedComponentsWithStats(ink,8)
big=max(range(1,nlab), key=lambda i: stats[i][4])  # 大CC（桥接后）
SPECK=[(283,66),(324,78),(416,105),(651,104),(344,125),(464,130),(269,142),(974,149),(336,151),(456,154),(80,166)]
sx=1.434; sy=1.438
k=np.ones((3,3),np.uint8)
# 大CC局部突出度分析：对每列，大CC最低行 vs "基线"（该列上下最近的大CC主体边界）
bx,by,bw,bh,ba=stats[big]
mask=(lab==big).astype(np.uint8)*255
# 用形态学开运算（按列方向 erode/dilate 长竖核）找"主干"：突出物高度<=T 会被开运算去掉
for T in [6,10,14,20]:
    vkernel=np.ones((T+1,1),np.uint8)  # 竖向核长度 T+1（erode removes protrusions <= T）
    opened=cv2.morphologyEx(mask,cv2.MORPH_OPEN,vkernel)
    diff=mask-opened  # 被去掉的突出墨
    r=int(diff.sum()/255)
    tb=int(((mask[:320]-opened[:320]).clip(0,255)).sum()/255)
    print(f"竖开 T={T}: 去除突出墨={r} 顶带={tb}")
