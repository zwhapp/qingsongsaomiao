#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""诊断三图行投影：找出能把文字行切开的阈值。"""
import cv2, numpy as np, os
D = os.path.dirname(os.path.abspath(__file__))
for name in ['wps', 'app', 'orig']:
    img = cv2.imread(os.path.join(D, name + '.jpg'), cv2.IMREAD_GRAYSCALE)
    h, w = img.shape
    bw = cv2.threshold(img, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)[1]
    proj = (bw > 0).sum(axis=1)
    print(f"\n=== {name} h={h} w={w} ink_total={int(proj.sum()//w)} ===")
    print("  投影分位数:", [int(np.percentile(proj, p)) for p in [10,25,50,75,90,95,99]])
    for thr in [w*0.003, w*0.01, w*0.02, w*0.05, w*0.10]:
        mask = proj > thr
        # count runs
        runs = []
        y = 0
        while y < h:
            if mask[y]:
                y0 = y
                while y < h and mask[y]: y += 1
                runs.append((y0, y))
            else:
                y += 1
        valid = [r for r in runs if 8 <= r[1]-r[0] <= h*0.10]
        print(f"  thr={thr:6.1f}: runs={len(runs):3d} valid={len(valid):3d} "
              f"valid长中位={int(np.median([r[1]-r[0] for r in valid])) if valid else 0}")
    # 打印每 50 行的最大投影（缩略）
    step = max(1, h//40)
    vals = [int(proj[y:min(h,y+step)].max()) for y in range(0,h,step)]
    print("  每段最大投影:", vals)
