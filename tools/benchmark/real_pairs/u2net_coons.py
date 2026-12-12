"""用 U2Net mask 的四条弧边构造 Coons patch, 把弯页曲面展平成矩形.
相比单透视(只直化外框, 内部文字仍弯), Coons 用四条边界曲线插值内部形变.
纯离线诊断. 用法: py u2net_coons.py incoming/batch_bent_book_03
"""
import sys, os, cv2, numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from ocr_util import ocr_lines, ocr_chars, normalize

sys.path.insert(0, HERE)
from u2net_quad_warp import mask_edges, quad_from_mask

def smooth_curve(vals, idx, k=41):
    """在 idx(像素坐标) 上对 vals 做高斯平滑, 返回可 interp 的 (idx, smooth)."""
    ok = ~np.isnan(vals)
    v = vals[ok].astype(np.float32)
    i = idx[ok]
    v = cv2.GaussianBlur(v.reshape(-1, 1), (1, k), 0).ravel()
    return i, v

def coons_map(mask, outw=1600, outh=2700, curve_frac=(0.06, 0.94)):
    H, W = mask.shape
    L, R, T, B = mask_edges(mask)
    quad = quad_from_mask(mask, verbose=False)
    TL, TR, BR, BL = [tuple(p) for p in quad]

    # 上下边: y=T(x)/B(x), x 范围取 quad 顶/底两端
    xs = np.arange(W)
    ti, tv = smooth_curve(T, xs)
    bi, bv = smooth_curve(B, xs)
    # 左右边: x=L(y)/R(y), y 范围
    ys = np.arange(H)
    li, lv = smooth_curve(L, ys)
    ri, rv = smooth_curve(R, ys)

    gu, gv = np.meshgrid(np.linspace(0, 1, outw), np.linspace(0, 1, outh))
    # 边界插值函数: 在归一化 u/v 下取对应像素坐标
    # 顶/底边在 u∈[0,1] 从 TL.x→TR.x / BL.x→BR.x
    xt_top = np.linspace(TL[0], TR[0], outw)
    xt_bot = np.linspace(BL[0], BR[0], outw)
    yt_top = np.interp(xt_top, ti, tv)
    yt_bot = np.interp(xt_bot, bi, bv)
    # 左/右边在 v∈[0,1] 从 TL.y→BL.y / TR.y→BR.y
    yl_left = np.linspace(TL[1], BL[1], outh)
    yl_right = np.linspace(TR[1], BR[1], outh)
    xl_left = np.interp(yl_left, li, lv)
    xl_right = np.interp(yl_right, ri, rv)

    # Coons: P(u,v) = (1-v)Top(u)+v Bot(u)+(1-u)Left(v)+u Right(v) - bilinear corners
    X = ((1 - gv) * xt_top[None, :] + gv * xt_bot[None, :]
         + (1 - gu) * xl_left[:, None] + gu * xl_right[:, None]
         - ((1 - gu) * (1 - gv) * TL[0] + gu * (1 - gv) * TR[0]
            + gu * gv * BR[0] + (1 - gu) * gv * BL[0]))
    Y = ((1 - gv) * yt_top[None, :] + gv * yt_bot[None, :]
         + (1 - gu) * yl_left[:, None] + gu * yl_right[:, None]
         - ((1 - gu) * (1 - gv) * TL[1] + gu * (1 - gv) * TR[1]
            + gu * gv * BR[1] + (1 - gu) * gv * BL[1]))
    return X.astype(np.float32), Y.astype(np.float32)

def main():
    d = sys.argv[1] if len(sys.argv) > 1 else 'incoming/batch_bent_book_03'
    tag = os.path.basename(d.rstrip('/\\'))
    orig = cv2.imread(os.path.join(d, 'orig.jpg'))
    mask = cv2.imread('C:/tmp/%s_u2net_mask.jpg' % tag, cv2.IMREAD_GRAYSCALE) > 0
    print('==', tag)
    mapx, mapy = coons_map(mask)
    out = cv2.remap(orig, mapx, mapy, cv2.INTER_LINEAR,
                    borderMode=cv2.BORDER_CONSTANT, borderValue=(255, 255, 255))
    cv2.imwrite('C:/tmp/%s_coons_full.jpg' % tag, out)
    s = 900 / out.shape[0]
    cv2.imwrite('C:/tmp/%s_coons.jpg' % tag, cv2.resize(out, None, fx=s, fy=s))
    lines = ocr_lines(out)
    txt = ''.join(t for t, _, _ in lines)
    print('Coons warp size=%dx%d lines=%d chars=%d' % (
        out.shape[1], out.shape[0], len(lines), len(normalize(txt))))
    wps = cv2.imread(os.path.join(d, 'wps.jpg'))
    wl = ocr_lines(wps)
    print('WPS           lines=%d chars=%d' % (len(wl), len(normalize(''.join(t for t, _, _ in wl)))))

if __name__ == '__main__':
    main()
