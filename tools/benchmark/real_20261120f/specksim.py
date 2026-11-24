"""新判据模拟：顶部带内宽扁低填充 CC 清除（bbox），作用于真机 v70 out."""
import cv2, numpy as np
def clear_specks(img):
    h,w=img.shape; top=int(h*0.08)
    band=(img[:top]==0).astype(np.uint8)
    ncc,lab,st,_=cv2.connectedComponentsWithStats(band,8)
    out=img.copy(); n=0; area=0
    for i in range(1,ncc):
        x,y,ww,hh,a=[int(v) for v in st[i]]
        if hh<=8 and ww>=25 and a/max(1,ww*hh)<=0.6:
            out[y:y+hh, x:x+ww]=255; n+=1; area+=a
    return n,area,out
img=cv2.imread("v70_p61_out.png",0)
n,area,clean=clear_specks(img)
print("specks cleared:",n,"px:",area)
cv2.imwrite("_clean_top.png",clean)
# 验证：顶部带内是否还有宽扁碎块
top=int(4000*0.08)
band=(clean[:top]==0).astype(np.uint8)
ncc,_,st,_=cv2.connectedComponentsWithStats(band,8)
loose=[tuple(int(v) for v in st[i]) for i in range(1,ncc) if st[i][3]<=10 and st[i][2]>=25]
print("remaining flat CCs(h<=10,w>=25):",len(loose))
# 巨型桥接 CC 里是否还含乱纹像素？看 y<80 区域墨分布对比 orig 标定位置映射
orig=cv2.imread("orig.jpg",0); ow,oh=orig.shape; W,H=clean.shape; sx=W/ow; sy=H/oh
specks_orig=[(283,66,40,5),(324,78,73,6),(416,105,67,6),(651,104,47,6),(344,125,55,5),
 (464,130,40,5),(269,142,45,6),(974,149,44,5),(336,151,56,5),(456,154,50,6),(80,166,43,6)]
tot=0; gone=0
for tup in specks_orig:
    x,y,w2,h2=tup
    X,Y=int(x*sx),int(y*sy); Ws,Hs=int(w2*sx)+1,int(h2*sy)+1
    roi=clean[Y:Y+Hs, X:X+Ws]
    c=(roi==0).sum()
    tot+=c
    if c==0: gone+=1
print("orig 标定乱纹位置残留墨px:",tot,"完全干净:",gone,"/",len(specks_orig))
