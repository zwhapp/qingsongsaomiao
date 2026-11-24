# -*- coding: utf-8 -*-
"""
离线精确复现 DocumentGeometry.estimateOrientationFromGray / textInkMask / projectionScore,
用用户给的真实书页照片定位「正立书页被误判横躺旋转90°」的根因。

逐行对照 Kotlin，保证口径一致：
  SKEW_MAX_EDGE=1000, 内部再降到 400, ORI_TURN_RATIO=1.3
"""
import cv2, numpy as np, os, sys, io, json

SKEW_MAX_EDGE = 1000
ORI_TURN_RATIO = 1.3

def percentile_level(gray, q):
    hist = np.bincount(gray.ravel(), minlength=256).astype(np.float64)
    target = gray.size * q
    acc = 0.0
    for i in range(256):
        acc += hist[i]
        if acc >= target:
            return float(i)
    return 255.0

def text_ink_mask(gray, debug=False):
    paper = percentile_level(gray, 0.85)
    if paper < 40.0:
        return None, dict(skip="paper<40", paper=paper)
    bright = np.where(gray >= paper * 0.75, 255, 0).astype(np.uint8)
    n, labels, stats, cents = cv2.connectedComponentsWithStats(bright, 8)
    if n <= 1:
        return None, dict(skip="n<=1", paper=paper)
    areas = stats[1:, cv2.CC_STAT_AREA]
    best = 1 + int(np.argmax(areas))
    page = (labels == best).astype(np.uint8) * 255
    closeK = cv2.getStructuringElement(cv2.MORPH_RECT, (25, 25))
    erodeK = cv2.getStructuringElement(cv2.MORPH_RECT, (7, 7))
    page = cv2.morphologyEx(page, cv2.MORPH_CLOSE, closeK)
    interior = cv2.erode(page, erodeK)
    inkInv = np.where(gray < paper * 0.60, 255, 0).astype(np.uint8)
    ink = np.minimum(inkInv, interior)
    cnt = int(np.count_nonzero(ink))
    if cnt < 0.002 * gray.size:
        return None, dict(skip="ink<0.2%", paper=paper, inkcnt=cnt)
    return ink, dict(paper=paper, inkcnt=cnt, inkratio=cnt/gray.size,
                     page_area=float(stats[best, cv2.CC_STAT_AREA]))

def projection_score(ink, angle_deg):
    h, w = ink.shape
    rad = np.deg2rad(angle_deg)
    c = abs(np.cos(rad)); s = abs(np.sin(rad))
    nw = int(c*w + s*h) + 2
    nh = int(s*w + c*h) + 2
    M = cv2.getRotationMatrix2D((w/2.0, h/2.0), angle_deg, 1.0)
    M[0, 2] += nw/2.0 - w/2.0
    M[1, 2] += nh/2.0 - h/2.0
    rot = cv2.warpAffine(ink, M, (nw, nh), flags=cv2.INTER_NEAREST,
                         borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    proj = rot.sum(axis=1).astype(np.float64)  # reduce SUM dim=1
    smoothRows = max(7, nh // 30)
    smooth = cv2.boxFilter(proj.reshape(-1,1), cv2.CV_64F, (1, smoothRows),
                           normalize=True, borderType=cv2.BORDER_REPLICATE).ravel()
    resid = proj - smooth
    return float(resid.std() ** 2)

def estimate_orientation(gray, detail=False):
    ink, info = text_ink_mask(gray)
    if ink is None:
        return 0, info
    longest = max(ink.shape[1], ink.shape[0])
    if longest > 400:
        k = 400.0 / longest
        small = cv2.resize(ink, (int(ink.shape[1]*k), int(ink.shape[0]*k)),
                           interpolation=cv2.INTER_NEAREST)
    else:
        small = ink.copy()
    s0s = []
    a = -3.0
    while a <= 3.0:
        s0s.append(projection_score(small, a)); a += 0.25
    s9s = []
    a = 87.0
    while a <= 93.0:
        s9s.append(projection_score(small, a)); a += 0.25
    score0 = max(s0s); score90 = max(s9s)
    ratio = score90 / score0 if score0 > 0 else float('inf')
    ret = 90 if score90 > ORI_TURN_RATIO * score0 else 0
    info.update(score0=score0, score90=score90, ratio=ratio, ret=ret,
                best0=-3.0+0.25*int(np.argmax(s0s)), best90=87.0+0.25*int(np.argmax(s9s)))
    return ret, info

def downscale_skew(bgr):
    h, w = bgr.shape[:2]
    longest = max(w, h)
    if longest <= SKEW_MAX_EDGE:
        return bgr
    k = SKEW_MAX_EDGE / longest
    return cv2.resize(bgr, (max(int(w*k),1), max(int(h*k),1)), interpolation=cv2.INTER_AREA)

def run(path, label, rotate_cw=0):
    bgr = cv2.imread(path)
    if bgr is None:
        print(f"  {label}: MISSING {path}"); return
    if rotate_cw:
        bgr = cv2.rotate(bgr, cv2.ROTATE_90_CLOCKWISE if rotate_cw==90 else cv2.ROTATE_90_COUNTERCLOCKWISE)
    work = downscale_skew(bgr)
    gray = cv2.cvtColor(work, cv2.COLOR_BGR2GRAY)
    ret, info = estimate_orientation(gray)
    if 'skip' in info:
        print(f"  {label:<28} SKIP {info['skip']}  paper={info.get('paper',0):.0f}")
    else:
        print(f"  {label:<28} ret={ret:>2}  ratio={info['ratio']:6.3f}  "
              f"s0={info['score0']:.3e} s90={info['score90']:.3e}  "
              f"paper={info['paper']:.0f} ink%={info['inkratio']*100:.2f}  "
              f"best0={info['best0']:.2f} best90={info['best90']:.2f}")

if __name__ == "__main__":
    d = os.path.join(os.path.dirname(__file__), "real_orientation")
    print("=== WPS 正立结果（黄金对照，期望 ret=0）===")
    run(os.path.join(d, "wps1.jpg"), "wps1 正立竖版")
    run(os.path.join(d, "wps2.jpg"), "wps2 正立竖版")
    print("=== 原始照片（正立，期望 ret=0）===")
    run(os.path.join(d, "orig1.jpg"), "orig1 原图")
    run(os.path.join(d, "orig2.jpg"), "orig2 原图")
    print("=== app 输出（当前横躺，期望算法仍能识别方向）===")
    run(os.path.join(d, "app1.jpg"), "app1 横躺(现状)")
    run(os.path.join(d, "app1.jpg"), "app1 旋回正立", rotate_cw=270)
