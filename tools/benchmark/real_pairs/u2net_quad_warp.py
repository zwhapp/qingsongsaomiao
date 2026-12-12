"""从 U2Net 纸面 mask 拟合 4 角点, 做透视铺平, 对比 OCR.
替代之前逐行横向拉伸(会扭曲字形). 纯离线诊断, 不改 app.
用法: py u2net_quad_warp.py incoming/batch_bent_book_03 [orig|wps]
"""
import sys, os, cv2, numpy as np

sys.path.insert(0, '..')
from ocr_util import ocr_texts, ocr_chars

def mask_edges(mask):
    H, W = mask.shape
    L = np.full(H, np.nan); R = np.full(H, np.nan)
    for y in range(H):
        xs = np.flatnonzero(mask[y])
        if len(xs):
            L[y] = xs[0]; R[y] = xs[-1]
    T = np.full(W, np.nan); B = np.full(W, np.nan)
    for x in range(W):
        ys = np.flatnonzero(mask[:, x])
        if len(ys):
            T[x] = ys[0]; B[x] = ys[-1]
    return L, R, T, B

def fit_line(x, y, lo=0.12, hi=0.88, deg=1):
    """在 [lo,hi] 分位区间稳健拟合 y=poly(x)."""
    ok = ~np.isnan(x) & ~np.isnan(y)
    x, y = x[ok], y[ok]
    if len(x) < 10:
        return None
    n = len(x)
    sel = (np.arange(n) >= n * lo) & (np.arange(n) < n * hi)
    return np.polyfit(x[sel], y[sel], deg)

def intersect(c1, c2):
    """两条直线 y=m1 x+b1 (作为 x(y) 形式). 这里都表示 x=poly(y) 或 y=poly(x)."""
    # c: [m, b] 表示 first = m*second + b
    m1, b1 = c1; m2, b2 = c2
    # x = m1*y+b1 ; y = m2*x+b2  -> x = m1*(m2*x+b2)+b1
    den = 1 - m1 * m2
    if abs(den) < 1e-9:
        return None
    x = (m1 * b2 + b1) / den
    y = m2 * x + b2
    return (x, y)

def quad_from_mask(mask, verbose=True):
    H, W = mask.shape
    L, R, T, B = mask_edges(mask)
    ys = np.arange(H); xs = np.arange(W)
    # 左右缘: x = f(y)
    cL = fit_line(ys, L, 0.10, 0.90)
    cR = fit_line(ys, R, 0.10, 0.90)
    # 上下缘: y = f(x)
    cT = fit_line(xs, T, 0.15, 0.85)
    cB = fit_line(xs, B, 0.15, 0.85)
    # 交点 (顺序 TL,TR,BR,BL)
    TL = intersect(cL, cT)   # x=L(y), y=T(x)
    TR = intersect(cR, cT)
    BR = intersect(cR, cB)
    BL = intersect(cL, cB)
    quad = np.float32([TL, TR, BR, BL])
    if verbose:
        print('  mask edges: L slope=%.4f  R slope=%.4f  T slope=%.4f  B slope=%.4f' % (
            cL[0], cR[0], cT[0], cB[0]))
        print('  quad TL=%.0f,%.0f TR=%.0f,%.0f BR=%.0f,%.0f BL=%.0f,%.0f' % tuple(quad.ravel()))
    return quad

def warp(orig, quad, pad=0.0):
    TL, TR, BR, BL = quad
    w = max(np.linalg.norm(TR - TL), np.linalg.norm(BR - BL))
    h = max(np.linalg.norm(BL - TL), np.linalg.norm(BR - TR))
    w, h = int(round(w)), int(round(h))
    dst = np.float32([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]])
    M = cv2.getPerspectiveTransform(quad, dst)
    out = cv2.warpPerspective(orig, M, (w, h), flags=cv2.INTER_LINEAR,
                              borderMode=cv2.BORDER_CONSTANT, borderValue=(255, 255, 255))
    return out

def save_preview(out, name, W=900):
    s = W / out.shape[1]
    cv2.imwrite('C:/tmp/%s.jpg' % name, cv2.resize(out, None, fx=s, fy=s))

def main():
    d = sys.argv[1] if len(sys.argv) > 1 else 'incoming/batch_bent_book_03'
    tag = os.path.basename(d.rstrip('/\\'))
    orig = cv2.imread(os.path.join(d, 'orig.jpg'))
    mask = cv2.imread('C:/tmp/%s_u2net_mask.jpg' % tag, cv2.IMREAD_GRAYSCALE) > 0
    print('==', tag, orig.shape)
    quad = quad_from_mask(mask)
    out = warp(orig, quad)
    save_preview(out, tag + '_quadwarp')
    cv2.imwrite('C:/tmp/%s_quadwarp_full.jpg' % tag, out)
    print('  warp size=%dx%d  chars=%d' % (out.shape[1], out.shape[0], ocr_chars(out)))
    # 参照
    for name, p in [('WPS', os.path.join(d, 'wps.jpg')),
                    ('app', os.path.join(d, 'app.jpg'))]:
        im = cv2.imread(p) if os.path.exists(p) else None
        if im is not None:
            print('  %-4s size=%dx%d chars=%d' % (name, im.shape[1], im.shape[0], ocr_chars(im)))

if __name__ == '__main__':
    main()
