# -*- coding: utf-8 -*-
"""离线验证 ScanPipeline.isQuadUsable 内容安全门（P0-1）。

复刻 Kotlin 的三道判据（全图框/面积比/宽高比），喂真实样张 quad + 合成误检框，
确认：正常页全通过，页内竖条/极扁残条被拦。纯几何，不动像素算法。
"""
import cv2
import numpy as np
import os

D = os.path.dirname(os.path.abspath(__file__))


def detect(path):
    im = cv2.imread(path)
    if im is None:
        return None, 0, 0
    h, w = im.shape[:2]
    sc = 1080.0 / max(h, w)
    sm = cv2.resize(im, None, fx=sc, fy=sc)
    g = cv2.GaussianBlur(cv2.cvtColor(sm, cv2.COLOR_BGR2GRAY), (5, 5), 0)
    e = cv2.dilate(cv2.Canny(g, 40, 120), None, iterations=1)
    cs, _ = cv2.findContours(e, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    for c in sorted(cs, key=cv2.contourArea, reverse=True)[:8]:
        a = cv2.approxPolyDP(c, 0.02 * cv2.arcLength(c, True), True)
        if len(a) == 4:
            return a.reshape(4, 2).astype(float) / sc, w, h
    return None, w, h


def usable(q, w, h):
    area = 0.5 * abs(sum(
        q[i][0] * q[(i + 1) % 4][1] - q[(i + 1) % 4][0] * q[i][1]
        for i in range(4)))
    ratio = area / (w * h)
    rw = q[:, 0].max() - q[:, 0].min()
    rh = q[:, 1].max() - q[:, 1].min()
    aspect = rw / rh if rh > 0 else 99.0
    m = 0.03 * min(w, h)
    full = bool(q[0][0] <= m and q[0][1] <= m and
                q[1][0] >= w - m and q[2][0] >= w - m and q[2][1] >= h - m and
                q[3][0] <= m and q[3][1] >= h - m)
    return (not full and ratio >= 0.03 and 0.25 <= aspect <= 4.0), ratio, aspect, full


if __name__ == '__main__':
    print('=== 真实样张（经典 Canny 复刻 quad，正常页应 USABLE）===')
    for f in ['orig.jpg', 'user_p1_rot.jpg',
              'candidate_textonly_book2_raw.jpg', 'wps_pair_orig.jpg']:
        q, w, h = detect(os.path.join(D, f))
        if q is None:
            print('%-40s NO QUAD (检测失败→回退原图, 既有行为)' % f)
            continue
        ok, ratio, asp, full = usable(q, w, h)
        print('%-40s area=%.3f aspect=%.2f full=%s -> %s' %
              (f, ratio, asp, full, 'USABLE' if ok else 'BLOCK'))

    print()
    print('=== 合成误检（应 BLOCK）===')
    w, h = 1600, 2841
    synth = [
        ('页内竖条', [[600, 400], [900, 400], [900, 2500], [600, 2500]]),
        ('极扁残条', [[100, 100], [1500, 100], [1500, 250], [100, 250]]),
        ('正常A4', [[100, 100], [1500, 100], [1500, 2700], [100, 2700]]),
        ('宽表格', [[80, 200], [1520, 200], [1520, 900], [80, 900]]),
    ]
    all_ok = True
    for name, pts in synth:
        q = np.array(pts, dtype=float)
        ok, ratio, asp, full = usable(q, w, h)
        want = 'BLOCK' if name in ('页内竖条', '极扁残条') else 'USABLE'
        good = ('USABLE' if ok else 'BLOCK') == want
        all_ok = all_ok and good
        print('%-12s area=%.3f aspect=%.2f -> %-6s (期望 %s) %s' %
              (name, ratio, asp, 'USABLE' if ok else 'BLOCK', want,
               'OK' if good else 'NO'))
    print('SYNTH CHECK ' + ('PASS' if all_ok else 'FAIL'))
