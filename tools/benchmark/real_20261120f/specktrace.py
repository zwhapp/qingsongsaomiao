import cv2, numpy as np
img=cv2.imread("v70_p61_out.png",0)  # ink=black(0)
h,w=img.shape; top=int(h*0.08)
ink=(img==0).astype(np.uint8)*255
rowInk=ink[:top].sum(1)//255
print("first row with any ink:",int(np.argmax(rowInk>0)),"value",rowInk[int(np.argmax(rowInk>0))])
# band boundaries at >=30 threshold: find contiguous runs of rows >=30 in top 320
runs=[]; y=0
while y<top:
    while y<top and rowInk[y]<30: y+=1
    if y>=top: break
    e=y
    while e<top and rowInk[e]>=30: e+=1
    runs.append((y,e,e-y,float(rowInk[y:e].mean()/w)))
    y=e
for r in runs[:8]: print("band",r)
# per-row values rows 0..40
print("rowink[0:40]:", rowInk[:40].tolist())
