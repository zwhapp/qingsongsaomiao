"""诊断：真机 out 前 320 行的墨行结构，找乱纹带与正文带边界."""
import cv2, numpy as np
img=cv2.imread("v70_p61_out.png",0); h,w=img.shape
ink=(img==0).astype(np.uint8)          # ink 1/0
rowInk=ink.sum(1).astype(float)        # per-row ink px count
print("h,w:",h,w,"scanLimit(0.08):",int(np.ceil(h*0.08)))
# 打印每行墨数，找局部极小（带间空白）
vals=rowInk[:400].astype(int).tolist()
for i in range(0,400,20): print(i, vals[i:i+20])
