import cv2, numpy as np
img=cv2.imread("v70_p61_out.png",0)
h,w=img.shape; top=int(h*0.08)  # 320
ink=(img==0).astype(np.uint8)*255
band=ink[:top]
ncc,lab,st,_=cv2.connectedComponentsWithStats((band>0).astype(np.uint8),8)
comps=[tuple(int(v) for v in st[i]) for i in range(1,ncc)]
flat=[c for c in comps if c[3]<=6 and c[2]>=40]
print("total CCs in top 320:",len(comps)," flatWide:",len(flat))
# distribution of heights/widths
hs=sorted(set(c[3] for c in comps)); print("height values present:",hs[:15])
mid=[c for c in comps if 6<c[3]<=14 and c[2]>=40]
print("flatWide relaxed(<=14,h):",len(mid))
for c in mid[:10]: print("  ",c)
# sample crop of rows 0..80 full width -> save as png upscaled
crop=img[:90].copy()
cv2.imwrite("_top90.png", cv2.resize(crop,(w,360),interpolation=cv2.INTER_NEAREST))
