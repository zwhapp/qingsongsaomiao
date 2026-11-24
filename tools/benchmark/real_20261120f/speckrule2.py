"""评估 CC 形态判据：命中 p61 乱纹，不误伤正文."""
import cv2, numpy as np
img=cv2.imread("v70_p61_out.png",0); h,w=img.shape   # ink=black(0)
top=int(h*0.08)
nall,laball,stall,_=cv2.connectedComponentsWithStats((img==0).astype(np.uint8),8)
fills=[]
for i in range(1,nall):
    x,y,ww,hh,a=[int(v) for v in stall[i]]
    fills.append(a/max(1,ww*hh))
print("全页 CC fill 分位:", np.percentile(fills,[5,25,50,75,95]).round(3))
hits=[]
for i in range(1,nall):
    x,y,ww,hh,a=[int(v) for v in stall[i]]
    if hh<=8 and ww>=25 and a/max(1,ww*hh)<=0.6:
        hits.append((int(x),int(y),int(ww),int(hh),int(a)))
print("全页形态命中(h<=8,w>=25,fill<=0.6):",len(hits))
below=[t for t in hits if t[1]>=top]
inband=[t for t in hits if t[1]<top]
print("  y<320(顶部带内):",len(inband),"  y>=320:",len(below), below[:8])
# 正文文字行 CC 形态对照：取 y=400..800 区域大 CC 的 h/w/fill
print("正文区(320-800)CC形态样本:")
c=0
for i in range(1,nall):
    x,y,ww,hh,a=[int(v) for v in stall[i]]
    if 320<=y<800 and a>=150:
        print("   ",(int(x),int(y),int(ww),int(hh),int(a),round(a/max(1,ww*hh),3)))
        c+=1
        if c>=12: break
