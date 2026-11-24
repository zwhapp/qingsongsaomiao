#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""数据驱动：用 SIFT 把 app 输出配准到 WPS 输出，求真实形变场。
不做任何行检测/碗状假设。输出匹配点分布与拟合的 dy 场形态。"""
import cv2
import numpy as np
import os

D = os.path.dirname(os.path.abspath(__file__))

app = cv2.imread(os.path.join(D, 'user_new_v79.jpg'), cv2.IMREAD_GRAYSCALE)
wps = cv2.imread(os.path.join(D, 'wps.jpg'), cv2.IMREAD_GRAYSCALE)
print('app', app.shape, 'wps', wps.shape)

# 归一化到相同高度做特征尺度匹配
Hh = 1200
def rs(im):
    return cv2.resize(im, (int(im.shape[1]*Hh/im.shape[0]), Hh), interpolation=cv2.INTER_AREA)
A = rs(app)
W = rs(wps)
ha, wa = A.shape
hw, ww = W.shape
print('resized app', A.shape, 'wps', W.shape)

sift = cv2.SIFT_create(nfeatures=3000, contrastThreshold=0.02)
ka, da = sift.detectAndCompute(A, None)
kw, dw = sift.detectAndCompute(W, None)
print('keypoints app=%d wps=%d' % (len(ka), len(kw)))

flann = cv2.FlannBasedMatcher(dict(algorithm=1, trees=5), dict(checks=60))
knn = flann.knnMatch(da, dw, k=2)
good = []
for pair in knn:
    if len(pair) == 2:
        m, n = pair
        if m.distance < 0.7 * n.distance:
            good.append(m)
print('good matches', len(good))

if len(good) < 20:
    print('not enough matches'); raise SystemExit

# 源点(app) 目标点(wps)
src = np.float32([ka[m.queryIdx].pt for m in good])   # (x,y) in app
dst = np.float32([kw[m.trainIdx].pt for m in good])   # (x,y) in wps

# 画匹配点
vis = cv2.drawMatches(A, ka, W, kw, good[:80], None,
                      flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS)
cv2.imwrite(os.path.join(D, 'reg_matches.png'), vis)

# 归一化坐标到 [0,1]
xn = src[:, 0] / wa
yn = src[:, 1] / ha
# 目标 y 用比例映射回 app 尺度
dy = (dst[:, 1] / hw * ha) - src[:, 1]     # app 图中该点需要的垂直位移
dx = (dst[:, 0] / ww * wa) - src[:, 0]

# RANSAC 剔离群：先用鲁棒回归拟合 dy = f(xn,yn)
def design(xn, yn, deg=3):
    cols = []
    for i in range(deg+1):
        for j in range(deg+1-i):
            cols.append((xn**i)*(yn**j))
    return np.array(cols).T

X = design(xn, yn, 3)
# RANSAC
best = None
rng = np.random.default_rng(0)
for _ in range(3000):
    idx = rng.choice(len(good), 8, replace=False)
    co, *_ = np.linalg.lstsq(X[idx], dy[idx], rcond=None)
    resid = np.abs(dy - X @ co)
    inl = resid < np.median(resid)*2 + 3
    if best is None or inl.sum() > best[0]:
        best = (inl.sum(), co, inl)
inliers = best[2]
co = best[1]
print('inliers %d/%d' % (inliers.sum(), len(good)))
co_full, *_ = np.linalg.lstsq(X[inliers], dy[inliers], rcond=None)

# 评估拟合残差
pred = X @ co_full
print('dy fit residual: mean|e|=%.2f  std=%.2f px@H1200' %
      (np.mean(np.abs(dy[inliers]-pred[inliers])), np.std(dy[inliers]-pred[inliers])))

# 在不同 y、x 采样拟合场，看形态
print('\n拟合 dy 场 (px@H1200, +=需下移):')
print('      x=0.15   0.35   0.55   0.75   0.90')
for yv in [0.15, 0.3, 0.45, 0.6, 0.75, 0.9]:
    vals = [design(np.array([xv]), np.array([yv]),3) @ co_full for xv in [0.15,0.35,0.55,0.75,0.9]]
    print('y=%.2f '%yv + ' '.join('%+6.1f'%v[0] for v in vals))

# 按 y 分带，直接看内点的 dy~x 关系（无模型）
print('\n各 y 带内 dy 随 x 的变化（内点中位数, +=需下移）:')
for ylo, yhi in [(0.1,0.25),(0.25,0.4),(0.4,0.55),(0.55,0.7),(0.7,0.85),(0.85,1.0)]:
    m = inliers & (yn>=ylo) & (yn<yhi)
    if m.sum() < 8: 
        print('y[%.2f,%.2f] too few (%d)'%(ylo,yhi,m.sum())); continue
    bins = [(0.1,0.35),(0.35,0.55),(0.55,0.75),(0.75,0.92)]
    s=[]
    for xlo,xhi in bins:
        mm = m & (xn>=xlo)&(xn<xhi)
        s.append('%+6.1f'%np.median(dy[mm]) if mm.sum()>=3 else '   n/a')
    print('y[%.2f,%.2f] n=%2d x[.1 .35 .55 .75 .9]: '%(ylo,yhi,m.sum())+' '.join(s))
