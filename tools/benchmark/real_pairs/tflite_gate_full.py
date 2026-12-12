"""TFLite fp32 u2netp 全样本闸门+铺平+耗时, 作为进包前的最终离线标定.
纯离线诊断. 用法: py tflite_gate_full.py
"""
import sys, os, cv2, numpy as np, json, time
import tensorflow as tf
import onnxruntime as ort

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)
from ocr_util import ocr_chars, cer, ocr_texts
from u2net_paper_seg import normalize as prep
from u2net_coons import coons_map
from u2net_quad_warp import mask_edges

ML = os.path.join(HERE, '..', 'ml_models')
TLITE = os.path.join(ML, 'tfout', 'u2netp_float32.tflite')
ONNX = os.path.join(ML, 'u2netp.onnx')

def make_tf():
    it = tf.lite.Interpreter(model_path=TLITE, num_threads=4)
    it.allocate_tensors()
    return it

def tf_mask(img, it):
    h, w = img.shape[:2]
    x = prep(img).transpose(0, 2, 3, 1).astype(np.float32)
    it.set_tensor(it.get_input_details()[0]['index'], x)
    it.invoke()
    o = it.get_tensor(it.get_output_details()[0]['index'])[0, :, :, 0]
    o = (o - o.min()) / (o.max() - o.min() + 1e-8)
    return cv2.resize(o, (w, h)) > 0.5

def curvature(m):
    H, W = m.shape
    L, R, T, B = mask_edges(m)
    xs = np.arange(W)
    ok = ~np.isnan(B); i, v = xs[ok], B[ok]
    n = len(i); sel = (np.arange(n) >= n * 0.12) & (np.arange(n) < n * 0.88)
    i, v = i[sel], v[sel]
    c1 = np.polyfit(i, v, 1); c2 = np.polyfit(i, v, 2)
    r1 = np.sqrt(np.mean((np.polyval(c1, i) - v) ** 2))
    r2 = np.sqrt(np.mean((np.polyval(c2, i) - v) ** 2))
    return (r1 - r2) / (i[-1] - i[0])

def coons_ocr(img, m):
    mk = m.astype(np.uint8) * 255
    mx, my = coons_map(mk)
    f = cv2.remap(img, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=(255, 255, 255))
    mw = cv2.remap(mk, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    f[mw < 127] = 255
    return ocr_chars(f)

def main():
    man = json.load(open(os.path.join(HERE, 'manifest.json'), encoding='utf-8'))
    gt = {s['id']: (s.get('gt_text_manual') or '').strip() for s in man['samples']}
    it = make_tf()
    # 预热
    dummy = np.zeros((2841, 1600, 3), np.uint8); tf_mask(dummy, it)

    print('=== TFLite fp32 u2netp 全样本 ===')
    print('%-18s %-6s %-8s %-7s %-6s %-8s' % ('sample', 'fg', 'B.gain', '闸门', 'OCR', 'CER'))
    print('-' * 66)
    rows = [('incoming/batch_bent_book_01', True), ('incoming/batch_bent_book_02', True),
            ('incoming/batch_bent_book_03', True),
            ('pair11', False), ('pair12', False), ('pair13', False), ('pair18', False)]
    lat = []
    for d, is_bent in rows:
        if d.startswith('incoming'):
            img = cv2.imread(os.path.join(d, 'orig.jpg')); name = os.path.basename(d)
        else:
            img = cv2.imread(os.path.join(HERE, 'images', '%s_orig.jpg' % d)); name = d
        t = time.time(); m = tf_mask(img, it); lat.append((time.time() - t) * 1000)
        fg = float(m.mean()); bg = curvature(m)
        fire = (0.5 <= fg <= 0.95) and (bg >= 0.008)
        ocr = coons_ocr(img, m)
        c = round(cer(gt.get(name, ''), ''.join(ocr_texts(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)))), 3) if gt.get(name) else '-'
        mark = ('触发' if fire else '不触发') + ('✓' if fire == is_bent else '✗')
        print('%-18s %-6.2f %-8.4f %-7s %-6d %-8s' % (name, fg, bg, mark, ocr, c))
    print('-' * 66)
    print('推理耗时: mean %.0f ms / min %.0f / max %.0f (CPU 桌面, 手机上约 2-3x)' % (
        np.mean(lat), np.min(lat), np.max(lat)))
    print('模型: u2netp_float32.tflite %.2f MB (合规版已内置 TFLite runtime, 新增=0)' % (
        os.path.getsize(TLITE) / 1048576))

if __name__ == '__main__':
    main()
