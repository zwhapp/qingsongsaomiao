# -*- coding: utf-8 -*-
"""用 SIFT + RANSAC 反解 app 实际使用的裁切四边形。

原图 orig36.jpg 与 app 输出 p36.jpg 是同一页，用单应变换对齐后，
把输出的四个角映射回原图，即得"app 实际裁了原图哪一块"。
这比复刻检测器更可靠——直接量到真实行为。
"""
import os

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))


def main():
    src = cv2.imread(os.path.join(HERE, "orig36.jpg"))
    out = cv2.imread(os.path.join(HERE, "p36.jpg"))
    g1 = cv2.cvtColor(src, cv2.COLOR_BGR2GRAY)
    g2 = cv2.cvtColor(out, cv2.COLOR_BGR2GRAY)
    sift = cv2.SIFT_create(4000)
    k1, d1 = sift.detectAndCompute(g1, None)
    k2, d2 = sift.detectAndCompute(g2, None)
    print("特征点 原图=%d 输出=%d" % (len(k1), len(k2)))
    bf = cv2.BFMatcher()
    matches = bf.knnMatch(d2, d1, k=2)   # out -> src
    good = [m for m, n in matches if m.distance < 0.75 * n.distance]
    print("good matches =", len(good))
    if len(good) < 20:
        print("匹配不足，无法估计")
        return
    p_out = np.float32([k2[m.queryIdx].pt for m in good]).reshape(-1, 1, 2)
    p_src = np.float32([k1[m.trainIdx].pt for m in good]).reshape(-1, 1, 2)
    H, mask = cv2.findHomography(p_out, p_src, cv2.RANSAC, 5.0)
    inl = int(mask.sum())
    print("homography 内点 =", inl)
    ho, wo = out.shape[:2]
    hs, ws = src.shape[:2]
    corners_out = np.float32([[0, 0], [wo - 1, 0], [wo - 1, ho - 1], [0, ho - 1]]).reshape(-1, 1, 2)
    corners_src = cv2.perspectiveTransform(corners_out, H).reshape(-1, 2)
    print("输出四角 -> 原图坐标:")
    for name, p in zip(["TL", "TR", "BR", "BL"], corners_src):
        print("  %s = (%.1f, %.1f)  占幅 x=%.3f y=%.3f" % (name, p[0], p[1], p[0] / ws, p[1] / hs))
    # 输出边中点也映射一下，看是否直边
    mids = np.float32([[wo / 2, 0], [wo - 1, ho / 2], [wo / 2, ho - 1], [0, ho / 2]]).reshape(-1, 1, 2)
    ms = cv2.perspectiveTransform(mids, H).reshape(-1, 2)
    print("各边中点 -> 原图:", [(round(x, 1), round(y, 1)) for x, y in ms])

    vis = src.copy()
    cv2.polylines(vis, [corners_src.astype(np.int32)], True, (0, 0, 255), 6)
    for i, p in enumerate(corners_src):
        cv2.circle(vis, tuple(p.astype(int)), 14, (0, 255, 0), -1)
        cv2.putText(vis, ["TL", "TR", "BR", "BL"][i], (int(p[0]) + 16, int(p[1]) - 14),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.6, (0, 200, 0), 4)
    cv2.imwrite(os.path.join(HERE, "_actual_quad36.png"), vis)
    # 统计输出左右两侧暗像素，判断裁字程度
    g = cv2.cvtColor(out, cv2.COLOR_BGR2GRAY)
    ink = g < 128
    for name, band in [("left 2%", ink[:, :wo // 50]), ("right 2%", ink[:, -wo // 50:]),
                       ("top 2%", ink[:ho // 50, :]), ("bottom 2%", ink[-ho // 50:, :])]:
        print("  %s 墨占比 %.3f%%" % (name, 100.0 * band.mean()))


if __name__ == "__main__":
    main()
