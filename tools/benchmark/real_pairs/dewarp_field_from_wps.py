"""用 WPS 成品作 GT, SIFT 匹配 orig->wps, 拟合低维形变场并可视化.
纯诊断工具, 不改 app. 用法:
  python dewarp_field_from_wps.py incoming/batch_bent_book_03
"""
import sys, os, cv2, numpy as np

def resize_h(im, h=1200):
    s = h / im.shape[0]
    return cv2.resize(im, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)

def feats(x, y, deg):
    f = [np.ones_like(x)]
    for d in range(1, deg + 1):
        for i in range(d + 1):
            f.append(x ** i * y ** (d - i))
    return np.stack(f, 1)

def robust_fit(p1, p2, deg=2, iters=12, cutoff=0.02):
    F = feats(p1[:, 0], p1[:, 1], deg)
    w = np.ones(len(F))
    for _ in range(iters):
        c1 = np.linalg.lstsq(F * w[:, None], p2[:, 0] * w, rcond=None)[0]
        c2 = np.linalg.lstsq(F * w[:, None], p2[:, 1] * w, rcond=None)[0]
        r = np.hypot(F @ c1 - p2[:, 0], F @ c2 - p2[:, 1])
        w = 1.0 / (1.0 + (r / cutoff) ** 2)
    r = np.hypot(F @ c1 - p2[:, 0], F @ c2 - p2[:, 1])
    return c1, c2, r

def match(orig_path, wps_path):
    A = resize_h(cv2.imread(orig_path, 0))
    B = resize_h(cv2.imread(wps_path, 0))
    H0, W0 = A.shape
    sift = cv2.SIFT_create(nfeatures=6000, contrastThreshold=0.02, edgeThreshold=12)
    k1, d1 = sift.detectAndCompute(A, None)
    k2, d2 = sift.detectAndCompute(B, None)
    flann = cv2.FlannBasedMatcher(dict(algorithm=1, trees=5), dict(checks=80))
    knn = flann.knnMatch(d1, d2, k=2)
    good = [m for m, n in knn if m.distance < 0.72 * n.distance]
    p1 = np.float32([k1[m.queryIdx].pt for m in good]) / [W0, H0]
    p2 = np.float32([k2[m.trainIdx].pt for m in good]) / [B.shape[1], B.shape[0]]
    return A, B, p1, p2

def main(d):
    orig = os.path.join(d, 'orig.jpg')
    wps = os.path.join(d, 'wps.jpg')
    A, B, p1, p2 = match(orig, wps)
    print('matches', len(p1))
    for deg in (1, 2, 3):
        c1, c2, r = robust_fit(p1, p2, deg)
        ok = r < 0.02
        print('deg=%d inr=%d/%d rms(inr)=%.4f' % (deg, ok.sum(), len(r), np.sqrt((r[ok] ** 2).mean()) if ok.sum() else 0))
    deg = 2
    c1, c2, r = robust_fit(p1, p2, deg)
    ok = r < 0.02
    c1, c2, r2 = robust_fit(p1[ok], p2[ok], deg, iters=6)
    final_r = np.hypot(feats(p1[:, 0], p1[:, 1], deg) @ c1 - p2[:, 0],
                       feats(p1[:, 0], p1[:, 1], deg) @ c2 - p2[:, 1])
    ok = final_r < 0.02
    print('final inliers', ok.sum(), '/', len(p1), 'rms', np.sqrt((final_r[ok] ** 2).mean()))

    # 网格形变: 输出 target = f(source)
    gx, gy = np.meshgrid(np.linspace(0, 1, 9), np.linspace(0, 1, 9))
    F = feats(gx.ravel(), gy.ravel(), deg)
    tx = (F @ c1).reshape(gx.shape)
    ty = (F @ c2).reshape(gx.shape)
    print('\n位移场 (dx,dy) x9,y9 [归一化坐标]:')
    for j in range(9):
        print('  y=%.2f  dx=%s' % (gy[j, 0], ' '.join('%+.3f' % v for v in (tx[j] - gx[j]))))
    for j in range(9):
        print('  y=%.2f  dy=%s' % (gy[j, 0], ' '.join('%+.3f' % v for v in (ty[j] - gy[j]))))

    # 可视化: inlier 匹配 + 网格变形
    Acol = cv2.cvtColor(A, cv2.COLOR_GRAY2BGR)
    Ah, Aw = A.shape
    for src, dst, good in zip(p1, p2, ok):
        if not good:
            continue
        cv2.circle(Acol, (int(src[0] * Aw), int(src[1] * Ah)), 2, (0, 0, 255), -1)
    tag = os.path.basename(d.rstrip('/\\'))
    cv2.imwrite('/tmp/%s_matches.jpg' % tag, Acol)
    # 画出形变网格: 目标图上画 source 网格的映射位置
    Bcol = cv2.cvtColor(B, cv2.COLOR_GRAY2BGR)
    for j in range(9):
        pts = np.stack([tx[j] * B.shape[1], ty[j] * B.shape[0]], 1).astype(np.int32)
        cv2.polylines(Bcol, [pts], False, (0, 255, 0), 1)
    for i in range(9):
        pts = np.stack([tx[:, i] * B.shape[1], ty[:, i] * B.shape[0]], 1).astype(np.int32)
        cv2.polylines(Bcol, [pts], False, (0, 255, 0), 1)
    cv2.imwrite('/tmp/%s_deform_grid.jpg' % tag, Bcol)
    print('\nsaved /tmp/%s_matches.jpg /tmp/%s_deform_grid.jpg' % (tag, tag))

if __name__ == '__main__':
    main(sys.argv[1] if len(sys.argv) > 1 else 'incoming/batch_bent_book_03')
