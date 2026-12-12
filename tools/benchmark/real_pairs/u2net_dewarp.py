"""用 U2Net 纸面 mask 的四边弧线做曲面铺平 remap, 验证能否救回切字.
纯离线诊断. 用法: python u2net_dewarp.py incoming/batch_bent_book_03
"""
import sys, os, cv2, numpy as np

sys.path.insert(0, '..')
from ocr_util import ocr_texts

def dewarp(orig, mask, mode='lr'):
    """mode=lr: 仅按每行左右纸缘横向拉伸; mode=full: 四边都映射."""
    H, W = mask.shape
    rows = np.arange(H)
    L = np.zeros(H, int); R = np.zeros(H, int)
    for y in rows:
        xs = np.where(mask[y])[0]
        L[y] = xs.min() if len(xs) else 0
        R[y] = xs.max() if len(xs) else W - 1
    k = 51
    L = cv2.blur(L.astype(np.float32).reshape(-1, 1), (1, k)).ravel()
    R = cv2.blur(R.astype(np.float32).reshape(-1, 1), (1, k)).ravel()
    outw = int(np.median(R - L))
    outh = H
    gy, gx = np.mgrid[0:outh, 0:outw].astype(np.float32)
    sy = gy / (outh - 1) * (H - 1)
    Ly = np.interp(sy, rows, L); Ry = np.interp(sy, rows, R)
    mapx = (Ly + gx / (outw - 1) * (Ry - Ly)).astype(np.float32)
    mapy = np.broadcast_to(sy, (outh, outw)).astype(np.float32).copy()
    out = cv2.remap(orig, mapx, mapy, cv2.INTER_LINEAR,
                    borderMode=cv2.BORDER_CONSTANT, borderValue=(255, 255, 255))
    return out

def main():
    d = sys.argv[1] if len(sys.argv) > 1 else 'incoming/batch_bent_book_03'
    tag = os.path.basename(d.rstrip('/\\'))
    orig = cv2.imread(os.path.join(d, 'orig.jpg'))
    mask = cv2.imread('/tmp/%s_u2net_mask.jpg' % tag, 0) > 0
    out = dewarp(orig, mask)
    cv2.imwrite('/tmp/b03_u2net_dewarp.jpg', out)
    s = 900 / out.shape[0]
    cv2.imwrite('/tmp/b03_u2net_dewarp_small.jpg', cv2.resize(out, None, fx=s, fy=s))
    for name, p in [('U2Net-dewarp', None), ('WPS', os.path.join(d, 'wps.jpg'))]:
        im = out if p is None else cv2.imread(p)
        print('%-14s size=%4dx%4d OCR=%d' % (name, im.shape[1], im.shape[0], len(''.join(ocr_texts(im)))))

if __name__ == '__main__':
    main()
