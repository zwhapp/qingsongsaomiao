import cv2, numpy as np
img=cv2.imread("v70_p61_out.png",0); h,w=img.shape   # ink=black(0)
ink=(img==0).astype(np.uint8)*255
nlab,lab,stats,cn=cv2.connectedComponentsWithStats(ink,8)
# 大CC bbox y=0..336：内部空洞（纸=0 in ink mask）中，宽扁空洞的形态统计
inv=255-ink  # paper=255 within? actually full page: paper=255,ink=0 -> inv: ink=0,paper=255; holes of giant ink CC = paper pixels inside bbox
nlabh,labh,statsh,cnh=cv2.connectedComponentsWithStats(255-ink,8)  # CC of paper incl bg
# 找背景label（触碰 y=0,x=0）
bg=labh[0,0]
holes=[i for i in range(1,nlabh) if i!=bg and statsh[i][1]<340]
sel=[]
for i in holes:
    x,y,ww,hh,a=statsh[i]
    sel.append((x,y,ww,hh,a))
print("paper CCs with top<340:",len(sel))
cands=[s for s in sel if s[2]>=15 and s[3]<=12]
print("wide-flat paper holes (w>=15,h<=12):",len(cands))
# 大CC内部空洞 vs bbox外（页面空白区）的空洞：空洞在大CC bbox内且不触bbox边=完全被墨包围
inside=[s for s in cands if s[0]>0 and s[1]>=0 and (s[0]+s[2])<w]
print("fully-ink-surrounded:",len(inside))
# 这些空洞若被 clear（填黑=paint ink）会增加墨；我们要的是清 speck ink，不是填洞。
# → 换思路：直接量化「speck ROI 里独立小 ink CC」的分布，看 pre 状态到底存不存在可清对象
SPECK=[(283,66),(324,78),(416,105),(651,104),(344,125),(464,130),(269,142),(974,149),(336,151),(456,154),(80,166)]
sx=1.434; sy=1.438
# 大CC label
biglab=[i for i in range(1,nlab) if stats[i][4]>5000 and stats[i][1]<320]
print("giant labels:",biglab)
tot=0
for (ox,oy) in SPECK:
    x=int(ox*sx); y=int(oy*sy)
    roi=lab[max(y-20,0):y+20, max(x-20,0):x+20]
    vals=set(np.unique(roi)) - {biglab[0] if biglab else -1, 0}
    smallpx=0
    for v in vals:
        if v<0: continue
        smallpx += int((roi==v).sum())
    tot+=smallpx
    print(f"speck({ox},{oy}) roi={roi.shape} non-bigCC ink px={smallpx}")
print("total independent-CC ink in speck ROIs:",tot)
