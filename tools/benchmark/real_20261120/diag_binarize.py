# -*- coding: utf-8 -*-
import cv2, numpy as np, os, sys
root=os.path.dirname(os.path.abspath(__file__))
p=sys.argv[1] if len(sys.argv)>1 else os.path.join(root,'modeGRAY_p47_out.png')
g=cv2.imread(p,cv2.IMREAD_GRAYSCALE)
h,w=g.shape
longest=max(h,w); win=(longest//65); win=max(15,min(201,win)); win|=1
f=g.astype(np.float32)
mean=cv2.boxFilter(f,-1,(win,win))
sq=cv2.boxFilter(f*f,-1,(win,win))
std=np.sqrt(np.maximum(sq-mean*mean,0))
def sau(k,R=128.0): return mean*(1-k)+mean*std*(k/R)
ts=sau(0.34); tw=sau(0.18)
strong=(f<ts); weak=(f<tw)
print('gray',g.shape,'win',win,'strong ink%%',strong.mean()*100,'weak ink%%',weak.mean()*100)
# closure same as Kotlin
seed=strong.copy()
prev=-1
for i in range(64):
    grown=cv2.dilate(seed,np.ones((3,3),np.uint8),iterations=1)
    grown=grown & weak
    cnt=int(grown.sum())
    seed=grown
    if cnt==prev: break
    prev=cnt
print('closure ink%%',seed.mean()*100,'iters',i+1)
out=np.where(seed,0,255).astype(np.uint8)
for n,m in [('strong',strong),('weak',weak),('closure',seed),('bin0',out>0)]:
    if m.dtype!=np.uint8: m=(m*255).astype(np.uint8)
    crop=m[0:int(h*0.30),:]
    cv2.imwrite(os.path.join(root,'_stage_%s.png'%n),crop)
