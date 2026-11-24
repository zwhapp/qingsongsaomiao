import cv2, numpy as np, glob, os, sys

def analyze(f, verbose=False):
    im=cv2.imread(f,0)
    if im is None: return None
    h,w=im.shape
    ink=(im==0).astype(np.uint8)*255
    nl,lab,st,_=cv2.connectedComponentsWithStats(ink,8)
    th=max(12.0, h*0.008); ta=max(300.0, h*0.12)
    bottoms=[]
    for i in range(1,nl):
        x,y,cw,ch,a=st[i]
        if ch>=th and a>=ta: bottoms.append(y+ch)
    if not bottoms:
        return (f,w,h,'NO_TEXT_CC',0,0,0,0)
    last=int(max(bottoms))
    row=(ink>0).sum(axis=1)
    blank=max(3,int(w*0.005))
    gap=max(40,int(h*0.012))
    # find blank run starting at/after last
    g0=None
    y=last
    while y<h:
        if row[y]<=blank:
            s=y
            while y<h and row[y]<=blank: y+=1
            if y-s>=gap: g0=(s,y); break
        else: y+=1
    if g0 is None:
        return (f,w,h,'NO_GAP',last,0,0,0)
    start=g0[1]
    tailink=int(row[start:].sum())
    tailh=h-start
    cleared=0
    if tailh>=int(h*0.015) and tailink>0:
        cleared=tailink
    return (f,w,h,'CLEAR' if cleared else 'KEEP',last,start,tailh,tailink)

files=['v73new_p62_out.png','v71_p61_out.png','v73_p61_out.png']+sorted(glob.glob('v73_*_out.png'))+sorted(glob.glob('v71r_*_out.png'))
print('%-26s %9s %6s %8s %6s %6s %8s'%('file','shape','verdict','lastText','start','tailH','tailInk'))
for f in dict.fromkeys(files):
    r=analyze(f)
    if r: print('%-26s %9dx%-4d %8s %8d %6d %6d %8d'%(r[0],r[1],r[2],r[3],r[4],r[5],r[6],r[7]))
