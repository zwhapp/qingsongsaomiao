"""对 U2Net mask 四角 warp 结果做二值化, 消除背字透出, 对比 OCR 字数/CER.
在 u2net_quad_warp 基础上补: 原始彩色 / 灰度 / 端侧复刻二值 / 去背字+二值.
纯离线诊断. 用法: py u2net_quad_warp.py 生成 full 图后跑本脚本.
"""
import sys, os, cv2, numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from ocr_util import ocr_chars, ocr_texts, cer, normalize
from bw_repro import binarize

sys.path.insert(0, HERE)
from u2net_quad_warp import quad_from_mask, warp

def showthrough_remove(gray, ksize=31):
    """背字是低频浅灰, 用大尺度黑帽/背景建模抬掉. 返回去透出后的灰度."""
    bg = cv2.GaussianBlur(gray, (0, 0), ksize)
    # 保留墨: out = 255 - (bg - gray) 放大小差异? 简单做法: 用 bg 当作照明归一
    # 浅灰背字 ~200, 正文墨 ~80, 纸 ~235. 用 bg 减掉低频起伏
    out = cv2.normalize(bg, None, 0, 255, cv2.NORM_MINMAX)
    return out

def score(name, img, gt=None):
    if img.ndim == 2:
        disp = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    else:
        disp = img
    n = ocr_chars(disp)
    line = '%s %-28s chars=%d' % (name, '', n)
    if gt:
        hyp = ''.join(ocr_texts(disp))
        line += '  CER=%.3f' % cer(gt, hyp)
    print(line)
    return n

def main():
    d = sys.argv[1] if len(sys.argv) > 1 else 'incoming/batch_bent_book_03'
    tag = os.path.basename(d.rstrip('/\\'))
    orig = cv2.imread(os.path.join(d, 'orig.jpg'))
    mask = cv2.imread('C:/tmp/%s_u2net_mask.jpg' % tag, cv2.IMREAD_GRAYSCALE) > 0
    quad = quad_from_mask(mask, verbose=False)
    out = warp(orig, quad)
    gray = cv2.cvtColor(out, cv2.COLOR_BGR2GRAY)

    print('==', tag, 'warp', out.shape)
    score('warp彩色', out)
    score('warp灰度', gray)
    # 端侧复刻二值 kWeak 扫描
    for kw in [0.08, 0.15, 0.22, 0.30]:
        b = binarize(gray, k_weak=kw)
        score('binarize kWeak=%.2f' % kw, b)
        cv2.imwrite('C:/tmp/%s_bin_kw%.2f.jpg' % (tag, kw), b)
    # 参考
    wps = cv2.imread(os.path.join(d, 'wps.jpg'))
    print('--- 参考 ---')
    score('WPS', wps)
    app = cv2.imread(os.path.join(d, 'app.jpg'))
    if app is not None:
        score('app', app)

if __name__ == '__main__':
    main()
