"""大CC竖开（向下突出度）方案精细标定：T=6/8/10，评估乱纹命中、正文误伤、灰底表头."""
import cv2, numpy as np
img=cv2.imread("v70_p61_out.png",0); h,w=img.shape   # ink=black(0)
ink=(img==0).astype(np.uint8)*255
nlab,lab,stats,cn=cv2.connectedComponentsWithStats(ink,8)
big=max(range(1,nlab), key=lambda i: stats[i][4])
SPECK=[(283,66),(324,78),(416,105),(651,104),(344,125),(464,130),(269,142),(974,149),(336,151),(456,154),(80,166)]
sx=1.434; sy=1.438
def apply(T):
    out=img.copy()
    mask=(lab==big).astype(np.uint8)*255
    vk=np.ones((T+1,1),np.uint8)
    opened=cv2.morphologyEx(mask,cv2.MORPH_OPEN,vk)
    diff=mask-opened  # 向下突出<=T的墨 -> 清除
    out[diff>0]=255
    return out,diff
def resid(out):
    tot=0; gone=0; detail=[]
    for (x,y,w2,h2) in [(s[0],s[1],45,7) for s in SPECK]:
        X,Y=int(x*sx),int(y*sy); Ws,Hs=int(45*sx)+1,int(7*sy)+1
        c=(out[Y:Y+Hs,X:X+Ws]==0).sum(); tot+=c
        if c==0: gone+=1
        detail.append(c)
    return tot,gone,detail
for T in [6,8,10]:
    out,diff=apply(T)
    tot,gone,d=resid(out)
    # 误伤：diff 在 y>=320（正文区）的像素
    body=int((diff[320:]>0).sum())
    # 顶部非大CC宽扁碎块（独立 speck CC）也统计残留
    top=320
    band=(out[:top]==0).astype(np.uint8)
    ncc,_,st,_=cv2.connectedComponentsWithStats(band,8)
    loose=[tuple(int(v) for v in st[i]) for i in range(1,ncc) if st[i][3]<=10 and st[i][2]>=25]
    print(f"T={T}: 清除总墨={int((diff>0).sum())} 正文区误伤={body} speckROI残墨={tot} 全净={gone}/11 looseTopCCs={len(loose)}")
    cv2.imwrite(f"_vopen_T{T}.png",out)
