import cv2, numpy as np
app=cv2.imread("v70_p61_out.png",0)
wps=cv2.imread("wps.jpg",0)
_,appb=cv2.threshold(app,128,255,cv2.THRESH_BINARY)  # ink=black->white? keep: app is already bw; ensure
h,w=app.shape
# resize wps to same dims for alignment
wprr=cv2.resize(wps,(w,h),cv2.INTER_AREA)
_,appb=cv2.threshold(app,128,255,cv2.THRESH_BINARY_INV)  # ink=255
_,wr=cv2.threshold(wprr,128,255,cv2.THRESH_BINARY_INV)
top=int(h*0.12)
ac=appb[:top].sum(1); wc=wr[:top].sum(1)
print("app top-band ink rows:",int((ac>0).sum()),"wps:",int((wc>0).sum()))
# row profile comparison: which rows have app ink but no wps ink (specks likely)
extra=[y for y in range(top) if ac[y]>0 and wc[y]==0]
print("app-only ink rows:",len(extra), extra[:40])
# visualize top strips side by side at 1:1 crop width 2294 height 480, scaled down x2
stripA=appb[:top]; stripW=wr[:top]
canvas=np.zeros((top*2+10,w),dtype=np.uint8)
canvas[:top]=stripA; canvas[top+10:]=stripW
cv2.imwrite("v70_top_strip_app_wps.png", 255-canvas)  # ink black for viewing
print("saved v70_top_strip_app_wps.png")
