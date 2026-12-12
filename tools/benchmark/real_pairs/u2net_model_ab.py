"""U2Net(176MB) vs U2Netp(4.4MB) 分割质量/铺平OCR/闸门 对比.
判定轻量模型能否替代全量, 为进包做评估. 纯离线诊断.
用法: py u2net_model_ab.py
"""
import sys, os, cv2, numpy as np, onnxruntime as ort

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)
from ocr_util import ocr_chars, cer, ocr_texts, normalize
from u2net_paper_seg import normalize as prep, IN
from u2net_coons import coons_map
from u2net_quad_warp import mask_edges
import json

MODELS = {
    'U2Net ': os.path.join(HERE, '..', 'ml_models', 'u2net.onnx'),
    'U2Netp': os.path.join(HERE, '..', 'ml_models', 'u2netp.onnx'),
}

def infer(img, sess):
    h, w = img.shape[:2]
    x = prep(img)
    out = sess.run(None, {sess.get_inputs()[0].name: x})[0]
    m = out[0, 0]
    m = (m - m.min()) / (m.max() - m.min() + 1e-8)
    return cv2.resize(m, (w, h), interpolation=cv2.INTER_LINEAR)

def curvature(mask):
    H, W = mask.shape
    L, R, T, B = mask_edges(mask)
    xs = np.arange(W); ys = np.arange(H)
    out = {}
    for name, idx, arr in [('T', xs, T), ('B', xs, B)]:
        ok = ~np.isnan(arr)
        i, v = idx[ok], arr[ok]
        n = len(i); sel = (np.arange(n) >= n * 0.12) & (np.arange(n) < n * 0.88)
        i, v = i[sel], v[sel]
        c1 = np.polyfit(i, v, 1); c2 = np.polyfit(i, v, 2)
        r1 = np.sqrt(np.mean((np.polyval(c1, i) - v) ** 2))
        r2 = np.sqrt(np.mean((np.polyval(c2, i) - v) ** 2))
        span = i[-1] - i[0]
        out[name] = (r1 - r2) / span if span else 0
    return out

def pipeline(img, sess):
    mk = (infer(img, sess) > 0.5).astype(np.uint8)
    fg = float(mk.mean())
    fg255 = mk * 255
    mx, my = coons_map(fg255)
    flat = cv2.remap(img, mx, my, cv2.INTER_LINEAR,
                     borderMode=cv2.BORDER_CONSTANT, borderValue=(255, 255, 255))
    cv = curvature(fg255)
    gate = (0.5 <= fg <= 0.95) and (cv['B'] >= 0.008)
    return dict(fg=fg, chars=ocr_chars(flat), gate=gate, b_gain=cv['B']), flat, fg255

def main():
    man = json.load(open(os.path.join(HERE, 'manifest.json'), encoding='utf-8'))
    gt = {s['id']: (s.get('gt_text_manual') or '').strip() for s in man['samples']}
    sess = {k: ort.InferenceSession(v, providers=['CPUExecutionProvider']) for k, v in MODELS.items()}
    bends = ['incoming/batch_bent_book_01', 'incoming/batch_bent_book_02', 'incoming/batch_bent_book_03']
    flats = ['pair11', 'pair12', 'pair13', 'pair18', 'pair03']

    print('%-18s | %-34s | %-34s' % ('sample', 'U2Net(176MB)', 'U2Netp(4.4MB)'))
    print('%-18s | %-34s | %-34s' % ('', 'OCR  fg  B.gain gate', 'OCR  fg  B.gain gate'))
    print('-' * 92)
    for grp, items in [('弯页', bends), ('平页', flats)]:
        print('=== %s ===' % grp)
        for d in items:
            if d.startswith('incoming'):
                img = cv2.imread(os.path.join(d, 'orig.jpg')); name = os.path.basename(d)
            else:
                img = cv2.imread(os.path.join(HERE, 'images', '%s_orig.jpg' % d)); name = d
            if img is None: continue
            cells = []
            for k in MODELS:
                r, flat, mk = pipeline(img, sess[k])
                cells.append('%4d %.2f %.4f %s' % (r['chars'], r['fg'], r['b_gain'], 'Y' if r['gate'] else '-'))
                # warp within mask check (inside only) for fair OCR? keep as-is for comparison
            print('%-18s | %-34s | %-34s' % (name, cells[0], cells[1]))
    print('-' * 92)
    # WPS 对照
    print('WPS 参照字数: b01=352 b02=536 b03=507')

if __name__ == '__main__':
    main()
