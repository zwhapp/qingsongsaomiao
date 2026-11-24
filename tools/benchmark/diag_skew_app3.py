# -*- coding: utf-8 -*-
"""精确复现 estimateSkewFromGray，测 app3 相对 wps3 的倾角为何没被端正。"""
import cv2, numpy as np, os
import diag_orientation_real as D

def estimate_skew(gray, detail=False):
    ink, info = D.text_ink_mask(gray)
    if ink is None:
        return None, info
    longest = max(ink.shape[1], ink.shape[0])
    if longest > 400:
        k = 400.0/longest
        small = cv2.resize(ink, (int(ink.shape[1]*k), int(ink.shape[0]*k)), interpolation=cv2.INTER_NEAREST)
    else:
        small = ink.copy()
    # 粗扫 ±45 步长3
    bestA, bestS = 0.0, -1.0
    a = -45.0
    while a <= 45.0:
        s = D.projection_score(small, a)
        if s > bestS: bestS, bestA = s, a
        a += 3.0
    # 细扫 ±3 步长0.25
    fineA, fineS = bestA, bestS
    a = bestA - 3.0
    while a <= bestA + 3.0:
        s = D.projection_score(small, a)
        if s > fineS: fineS, fineA = s, a
        a += 0.25
    info.update(skew=fineA, coarse=bestA, bestS=bestS)
    return fineA, info

def run(path, label):
    bgr = cv2.imread(path)
    if bgr is None:
        print(f"  {label}: MISSING"); return
    work = D.downscale_skew(bgr)
    gray = cv2.cvtColor(work, cv2.COLOR_BGR2GRAY)
    ang, info = estimate_skew(gray)
    if ang is None:
        print(f"  {label:<16} SKIP {info.get('skip')} paper={info.get('paper',0):.0f}")
    else:
        print(f"  {label:<16} skew={ang:+.2f}°  coarse={info['coarse']:+.1f}  "
              f"paper={info['paper']:.0f} ink%={info['inkratio']*100:.2f}  "
              f"hxw={work.shape[:2]}")

if __name__ == "__main__":
    d = os.path.join(os.path.dirname(__file__), "real_orientation2")
    print("=== app3（倾斜输出）===")
    run(os.path.join(d,"app3.jpg"), "app3 输出")
    print("=== wps3（水平黄金对照）===")
    run(os.path.join(d,"wps3.jpg"), "wps3 水平")
    print("=== 原图 ===")
    run(os.path.join(d,"orig3.jpg"), "orig3")
    run(os.path.join(d,"orig4.jpg"), "orig4")
    print("=== 上一批参考 ===")
    d1 = os.path.join(os.path.dirname(__file__), "real_orientation")
    run(os.path.join(d1,"app1.jpg"), "app1 横躺")
    run(os.path.join(d1,"wps1.jpg"), "wps1 水平")
