# -*- coding: utf-8 -*-
"""用 SIFT + RANSAC 反解「某个输出图」在原图上裁的是哪一块四边形。

  python diag_crop_quad.py orig36.jpg wps_ref/wps36.jpg [vis.png]

WPS 的输出就是目标效果，把它反解回原图坐标即可得"理想裁切四边形"，
作为我们检测器的基准（target quad）。
"""
import os
import sys

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))


def solve(src_path, out_path, vis_path=None):
    src = cv2.imread(src_path)
    out = cv2.imread(out_path)
    if src is None or out is None:
        print("读图失败", src_path, out_path)
        return
    g1 = cv2.cvtColor(src, cv2.COLOR_BGR2GRAY)
    g2 = cv2.cvtColor(out, cv2.COLOR_BGR2GRAY)
    sift = cv2.SIFT_create(6000)
    k1, d1 = sift.detectAndCompute(g1, None)
    k2, d2 = sift.detectAndCompute(g2, None)
    bf = cv2.BFMatcher()
    matches = bf.knnMatch(d2, d1, k=2)
    good = [m for m, n in matches if m.distance < 0.75 * n.distance]
    print(f"\n== {os.path.basename(out_path)} → {os.path.basename(src_path)} "
          f"src={src.shape[1]}x{src.shape[0]} out={out.shape[1]}x{out.shape[0]}")
    print(f"   特征点 src={len(k1)} out={len(k2)}  good={len(good)}")
    if len(good) < 20:
        print("   匹配不足")
        return
    p_out = np.float32([k2[m.queryIdx].pt for m in good]).reshape(-1, 1, 2)
    p_src = np.float32([k1[m.trainIdx].pt for m in good]).reshape(-1, 1, 2)
    H, mask = cv2.findHomography(p_out, p_src, cv2.RANSAC, 5.0)
    ho, wo = out.shape[:2]
    hs, ws = src.shape[:2]
    corners = cv2.perspectiveTransform(
        np.float32([[0, 0], [wo - 1, 0], [wo - 1, ho - 1], [0, ho - 1]]).reshape(-1, 1, 2), H
    ).reshape(-1, 2)
    print(f"   内点={int(mask.sum())}")
    for nm, p in zip(["TL", "TR", "BR", "BL"], corners):
        print(f"   {nm}=({p[0]:7.1f},{p[1]:7.1f})  x={p[0]/ws*100:5.1f}% y={p[1]/hs*100:5.1f}%")
    print(f"   左界≈{min(corners[:,0]):.0f} 右界≈{max(corners[:,0]):.0f} "
          f"上界≈{min(corners[:,1]):.0f} 下界≈{max(corners[:,1]):.0f}")
    if vis_path:
        vis = src.copy()
        cv2.polylines(vis, [corners.astype(np.int32)], True, (0, 0, 255), 5)
        for i, p in enumerate(corners):
            cv2.circle(vis, tuple(p.astype(int)), 12, (0, 255, 0), -1)
            cv2.putText(vis, ["TL", "TR", "BR", "BL"][i], (int(p[0]) + 14, int(p[1]) - 12),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.4, (0, 220, 0), 3)
        cv2.imwrite(vis_path, vis)
        print("   可视化:", vis_path)
    return corners


if __name__ == "__main__":
    if len(sys.argv) >= 3:
        solve(sys.argv[1], sys.argv[2], sys.argv[3] if len(sys.argv) > 3 else None)
    else:
        solve(os.path.join(HERE, "orig36.jpg"), os.path.join(HERE, "wps_ref/wps36.jpg"),
              os.path.join(HERE, "_wpsquad36.png"))
        solve(os.path.join(HERE, "orig46.jpg"), os.path.join(HERE, "wps_ref/wps46.jpg"),
              os.path.join(HERE, "_wpsquad46.png"))
