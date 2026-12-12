"""逐行 diff warp 输出 vs WPS, 并试全局阈值去背字. 纯离线诊断."""
import sys, os, cv2, numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from ocr_util import ocr_lines, ocr_chars, normalize

sys.path.insert(0, HERE)
from u2net_quad_warp import quad_from_mask, warp

def show(name, img, gt_lines=None):
    lines = ocr_lines(img)
    txt = ''.join(t for t, _, _ in lines)
    print('%-24s lines=%d chars=%d' % (name, len(lines), len(normalize(txt))))
    return [(t, b) for t, _, b in lines]

def global_thresh(gray, th):
    b = (gray < th).astype(np.uint8) * 0 + (gray >= th).astype(np.uint8) * 255
    return b

def main():
    d = sys.argv[1] if len(sys.argv) > 1 else 'incoming/batch_bent_book_03'
    tag = os.path.basename(d.rstrip('/\\'))
    orig = cv2.imread(os.path.join(d, 'orig.jpg'))
    mask = cv2.imread('C:/tmp/%s_u2net_mask.jpg' % tag, cv2.IMREAD_GRAYSCALE) > 0
    quad = quad_from_mask(mask, verbose=False)
    out = warp(orig, quad)
    gray = cv2.cvtColor(out, cv2.COLOR_BGR2GRAY)
    print('gray hist pct:', np.percentile(gray, [5, 25, 50, 75, 95]).astype(int).tolist())

    print('\n=== OCR 字数扫描 ===')
    show('warp彩色', out)
    show('warp灰度', gray)
    for th in [100, 120, 140, 160, 180, 200]:
        b = global_thresh(gray, th)
        show('global th=%d' % th, cv2.cvtColor(b, cv2.COLOR_GRAY2BGR))
        cv2.imwrite('C:/tmp/%s_gth%d.jpg' % (tag, th), b)
    wps = cv2.imread(os.path.join(d, 'wps.jpg'))
    wl = show('WPS', wps)

    print('\n=== WPS OCR 行 (前20) ===')
    for t, b in wl[:20]:
        xr = max(p[0] for p in b) / wps.shape[1]
        print('  xR=%.2f %s' % (xr, t[:50]))
    print('\n=== warp彩色 OCR 行 ===')
    ol = show('warp彩色 again', out)
    for t, b in ol[:20]:
        xr = max(p[0] for p in b) / out.shape[1]
        print('  xR=%.2f %s' % (xr, t[:50]))

if __name__ == '__main__':
    main()
