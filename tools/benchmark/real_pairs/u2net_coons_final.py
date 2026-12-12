"""U2Net+Coons 弯页铺平最终版: 展平 + mask 纸外置白 + 对比验证.
纯离线诊断, 不改 app. 用法: py u2net_coons_final.py incoming/batch_bent_book_03
输出 C:/tmp/<tag>_coons_clean.jpg
"""
import sys, os, cv2, numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from ocr_util import ocr_lines, ocr_chars, normalize

sys.path.insert(0, HERE)
from u2net_coons import coons_map

def main():
    d = sys.argv[1] if len(sys.argv) > 1 else 'incoming/batch_bent_book_03'
    tag = os.path.basename(d.rstrip('/\\'))
    orig = cv2.imread(os.path.join(d, 'orig.jpg'))
    mask = cv2.imread('C:/tmp/%s_u2net_mask.jpg' % tag, cv2.IMREAD_GRAYSCALE) > 0
    H, W = mask.shape
    mapx, mapy = coons_map(mask)
    flat = cv2.remap(orig, mapx, mapy, cv2.INTER_LINEAR,
                     borderMode=cv2.BORDER_CONSTANT, borderValue=(255, 255, 255))
    # 把 mask 也用同一张 remap 表 warp, 纸外置白
    m8 = (mask.astype(np.uint8) * 255)
    mw = cv2.remap(m8, mapx, mapy, cv2.INTER_LINEAR,
                   borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    inside = mw > 127
    out = flat.copy()
    out[~inside] = 255
    cv2.imwrite('C:/tmp/%s_coons_clean.jpg' % tag, out)
    s = 900 / out.shape[0]
    cv2.imwrite('C:/tmp/%s_coons_clean_s.jpg' % tag, cv2.resize(out, None, fx=s, fy=s))

    lc = ocr_lines(out); cc = len(normalize(''.join(t for t, _, _ in lc)))
    lf = ocr_lines(flat); cf = len(normalize(''.join(t for t, _, _ in lf)))
    wps = cv2.imread(os.path.join(d, 'wps.jpg'))
    lw = ocr_lines(wps); cw = len(normalize(''.join(t for t, _, _ in lw)))
    print('%s clean=%d(%d行) flat=%d(%d行) WPS=%d(%d行)' % (
        tag, cc, len(lc), cf, len(lf), cw, len(lw)))

if __name__ == '__main__':
    main()
