import cv2, numpy as np, math, sys, os

def order_corners(pts):
    P=[np.array(p,dtype=float) for p in pts]
    bysum=sorted(range(4),key=lambda i:P[i][0]+P[i][1])
    tl=bysum[0]; br=bysum[-1]
    rem=[i for i in range(4) if i not in (tl,br)]
    if len(rem)!=2: return None
    bydiff=sorted(rem,key=lambda i:P[i][1]-P[i][0])
    tr=bydiff[0]; bl=bydiff[-1]
    if tr==bl: return None
    return np.array([P[tl],P[tr],P[br],P[bl]])

def dist(a,b): return math.hypot(a[0]-b[0],a[1]-b[1])

def detect(path):
    im=cv2.imread(path)
    if im is None: return None
    h,w=im.shape[:2];WORK=1200
    k=WORK/max(w,h) if max(w,h)>WORK else 1.0
    work=cv2.resize(im,None,fx=k,fy=k,interpolation=cv2.INTER_LINEAR) if k<1 else im.copy()
    wh,ww=work.shape[:2];ia=ww*wh
    gray=cv2.cvtColor(work,cv2.COLOR_BGR2GRAY)
    ker=cv2.getStructuringElement(cv2.MORPH_RECT,(15,15))
    bh=cv2.morphologyEx(gray,cv2.MORPH_BLACKHAT,ker)
    strokes=cv2.threshold(bh,20,255,cv2.THRESH_BINARY)[1]
    density=cv2.GaussianBlur(strokes,(61,61),0)
    blocks=cv2.threshold(density,12,255,cv2.THRESH_BINARY)[1]
    ker=cv2.getStructuringElement(cv2.MORPH_RECT,(31,31))
    blocks=cv2.morphologyEx(blocks,cv2.MORPH_CLOSE,ker)
    blocks=cv2.morphologyEx(blocks,cv2.MORPH_OPEN,ker)
    n,labels,stats,_=cv2.connectedComponentsWithStats(blocks,8)
    labs=[i for i in range(1,n) if stats[i,4]>=ia*0.004 and stats[i,2]>=10 and stats[i,3]>=6]
    if not labs: return None,'no text blocks'
    textMask=np.isin(labels,labs).astype(np.uint8)
    ew=max(int(ww*0.15),8);eh=max(int(wh*0.15),8)
    small=cv2.resize(gray,(ew,eh),interpolation=cv2.INTER_AREA)
    paperSmall=cv2.dilate(small,cv2.getStructuringElement(cv2.MORPH_RECT,(9,9)))
    paperSmall=cv2.GaussianBlur(paperSmall,(0,0),3)
    paper=cv2.resize(paperSmall,(ww,wh),interpolation=cv2.INTER_LINEAR)
    pm=(gray.astype(np.float32)>=paper.astype(np.float32)*0.92).astype(np.uint8)
    n2,lab2,st2,_=cv2.connectedComponentsWithStats(pm,8)
    ov=np.bincount(lab2[textMask>0],minlength=n2)
    best=-1;bestOv=0
    for i in range(1,n2):
        if st2[i,4]<ia*0.05: continue
        if ov[i]>bestOv: bestOv=ov[i];best=i
    if best<0: return None,'no paper region'
    fg=(lab2==best).astype(np.uint8)
    fg=cv2.morphologyEx(fg,cv2.MORPH_CLOSE,cv2.getStructuringElement(cv2.MORPH_RECT,(11,11)))
    cs,_=cv2.findContours(fg,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
    bc=max(cs,key=lambda c:cv2.contourArea(c))
    c2f=bc.reshape(-1,2).astype(np.float32);peri=cv2.arcLength(c2f,True)
    quad=None;firstN=0
    for eps in [0.02,0.03,0.045,0.06]:
        ap=cv2.approxPolyDP(c2f,eps*peri,True).reshape(-1,2)
        firstN=len(ap)
        if firstN==4: quad=order_corners(ap);break
    if quad is None and 5<=firstN<=12:
        quad=order_corners(cv2.boxPoints(cv2.minAreaRect(c2f)))
    if quad is None: return None,'no quad n=%d'%firstN
    return quad,'n=%d'%firstN

def metrics(q):
    # 对角: d(TL,BR) 和 d(TR,BL)；邻边: 四条边
    d1=dist(q[0],q[2]);d2=dist(q[1],q[3])
    edges=[dist(q[0],q[1]),dist(q[1],q[2]),dist(q[2],q[3]),dist(q[3],q[0])]
    minE=min(edges);maxE=max(edges)
    # 病态信号：最短对角 / 最长邻边。正常矩形约 ~1.0+；错序时对角可能变成邻边级
    diagRatio=min(d1,d2)/maxE
    edgeRatio=minE/maxE
    return diagRatio,edgeRatio,d1,d2,edges

def main():
    import json
    m=json.load(open("manifest.json",encoding="utf-8"))
    paths={"pair22_BENT_BUG":"incoming/batch_bent_book_01/orig.jpg"}
    for smp in m["samples"]:
        p=os.path.join(smp["source_dir"],smp["orig_file"]).replace(chr(92),"/")
        if os.path.exists(p) and int(smp["id"][4:])>=10:
            paths[smp["id"]]=p
    print("%-20s %8s %8s %8s %8s %s"%("id","diagRat","edgeRat","diag1","diag2","info"))
    harm=0
    for tag,p in paths.items():
        q,info=detect(p)
        if q is None:
            print("%-20s DETECT-FAIL %s"%(tag,info));continue
        dr,er,d1,d2,edges=metrics(q)
        flag="  <== 病态(应拦截)" if dr<0.6 else ""
        if dr<0.6: harm+=1
        print("%-20s %8.3f %8.3f %8.0f %8.0f %s%s"%(tag,dr,er,d1,d2,info,flag))
    print("\n判据 diagRat<0.6：病态 %d 页，正常页最低 diagRat 见上表（应 >=0.9）"%harm)

if __name__=="__main__":
    main()
