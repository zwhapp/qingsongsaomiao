# -*- coding: utf-8 -*-
"""诊断：纸面亮区连通域构成，看主页面是否与相邻页/书脊粘连。"""
import os, sys
import cv2, numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
WORK_MAX_EDGE, STROKE_THR, DENSITY_THR = 1200, 20.0, 12.0
BG_EST_SCALE, PAPER_RATIO = 0.15, 0.92
MIN_BLOCK_AREA, MIN_REGION_AREA = 0.004, 0.05

def masks(src):
    h0, w0 = src.shape[:2]
    k = WORK_MAX_EDGE / float(max(h0, w0)) if max(h0, w0) > WORK_MAX_EDGE else 1.0
    work = cv2.resize(src, (int(w0*k), int(h0*k)), interpolation=cv2.INTER_AREA) if k != 1.0 else src
    sx, sy = w0/work.shape[1], h0/work.shape[0]
    gray = cv2.cvtColor(work, cv2.COLOR_BGR2GRAY)
    h, w = gray.shape; area = float(w*h)
    bh = cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, cv2.getStructuringElement(cv2.MORPH_RECT,(15,15)))
    _, strokes = cv2.threshold(bh, STROKE_THR, 255, cv2.THRESH_BINARY)
    density = cv2.GaussianBlur(strokes, (61,61), 0)
    _, blocks = cv2.threshold(density, DENSITY_THR, 255, cv2.THRESH_BINARY)
    k31 = cv2.getStructuringElement(cv2.MORPH_RECT,(31,31))
    blocks = cv2.morphologyEx(blocks, cv2.MORPH_CLOSE, k31)
    blocks = cv2.morphologyEx(blocks, cv2.MORPH_OPEN, k31)
    n, lab, st, _ = cv2.connectedComponentsWithStats(blocks, 8)
    keep = [i for i in range(1,n) if st[i,4] >= area*MIN_BLOCK_AREA and st[i,2]>=10 and st[i,3]>=6]
    tm = np.isin(lab, keep).astype(np.uint8)
    ew, eh = max(int(w*BG_EST_SCALE),8), max(int(h*BG_EST_SCALE),8)
    small = cv2.resize(gray, (ew,eh), interpolation=cv2.INTER_AREA)
    ps = cv2.GaussianBlur(cv2.dilate(small, cv2.getStructuringElement(cv2.MORPH_RECT,(9,9))), (0,0), 3.0)
    paper = cv2.resize(ps, (w,h), interpolation=cv2.INTER_LINEAR)
    pm = (gray.astype(np.float32) >= paper.astype(np.float32)*PAPER_RATIO).astype(np.uint8)
    return work, gray, pm, tm, sx, sy, area

for name in sys.argv[1:] or ["orig36.jpg"]:
    src = cv2.imread(os.path.join(HERE, name))
    work, gray, pm, tm, sx, sy, area = masks(src)
    h, w = gray.shape
    n, lab, st, _ = cv2.connectedComponentsWithStats(pm, 8)
    ov = np.bincount(lab[tm>0].ravel(), minlength=n)
    print("=== %s  work=%dx%d 区域数=%d" % (name, w, h, n-1))
    order = sorted(range(1,n), key=lambda i:-st[i,4])[:8]
    for i in order:
        x,y,cw,ch,a = st[i]
        print("  #%-3d area=%7d (%.1f%%img)  bbox=(%d,%d,%d,%d) xmax=%d/ymax=%d  textOv=%d"
              % (i, a, 100*a/area, x, y, cw, ch, x+cw, y+ch, ov[i]))
    # 最大重叠区
    best = max(range(1,n), key=lambda i: ov[i] if st[i,4]>=area*MIN_REGION_AREA else -1)
    print("  -> 选中 #%d  textOv=%d  bbox x[%d,%d] y[%d,%d]" % (best, ov[best], st[best,0], st[best,0]+st[best,2], st[best,1], st[best,1]+st[best,3]))
    vis = work.copy()
    colors = [(0,0,255),(0,255,0),(255,0,0),(0,255,255),(255,0,255),(255,255,0),(128,0,255),(0,128,255)]
    for j,i in enumerate(order):
        m = (lab==i).astype(np.uint8)
        cnts,_ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(vis, cnts, -1, colors[j%len(colors)], 3)
        x,y,cw,ch,a = st[i]
        cv2.putText(vis, "#%d"%i, (x+6, max(y+30, 30)), cv2.FONT_HERSHEY_SIMPLEX, 1.0, colors[j%len(colors)], 2)
    cv2.imwrite(os.path.join(HERE, "_page_%s.png" % name.split('.')[0]), vis)
    print("  写图 _page_%s.png" % name.split('.')[0])
