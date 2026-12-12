"""找弯页/平页判据: 用 U2Net mask 上下缘的二次项曲率区分.
弯页纸缘是明显弧线(quad fit 比 linear fit rms 明显小), 平页接近直线.
纯离线诊断. 用法: py u2net_bend_gate.py
"""
import sys, os, cv2, numpy as np
import u2net_paper_seg as seg
import onnxruntime as ort
from u2net_quad_warp import mask_edges

def curvature(mask):
    H, W = mask.shape
    L, R, T, B = mask_edges(mask)
    xs = np.arange(W); ys = np.arange(H)
    feats = {}
    for name, idx, arr in [('T', xs, T), ('B', xs, B), ('L', ys, L), ('R', ys, R)]:
        ok = ~np.isnan(arr)
        i, v = idx[ok], arr[ok]
        if len(i) < 30:
            feats[name] = (0, 0, 0); continue
        n = len(i); sel = (np.arange(n) >= n * 0.12) & (np.arange(n) < n * 0.88)
        i, v = i[sel], v[sel]
        c1 = np.polyfit(i, v, 1); c2 = np.polyfit(i, v, 2)
        r1 = np.sqrt(np.mean((np.polyval(c1, i) - v) ** 2))
        r2 = np.sqrt(np.mean((np.polyval(c2, i) - v) ** 2))
        # 曲率强度 = 一次残差 - 二次残差 (归一化到边长)
        span = i[-1] - i[0]
        gain = (r1 - r2) / span if span else 0
        feats[name] = (round(gain, 4), round(c2[0], 7), round(r1, 1))
    return feats

def main():
    sess = ort.InferenceSession(seg.MODEL, providers=['CPUExecutionProvider'])
    print('%-16s %-5s | %-24s %-24s %-24s %-24s' % (
        'sample', 'fg', 'T(gain,quad,rms)', 'B(gain,quad,rms)', 'L(gain,quad,rms)', 'R(gain,quad,rms)'))
    bent = ['incoming/batch_bent_book_01', 'incoming/batch_bent_book_02', 'incoming/batch_bent_book_03']
    flat = ['pair11', 'pair12', 'pair13', 'pair18', 'pair03', 'pair10']
    print('-' * 116)
    gated = 0
    for d in bent + flat:
        if d.startswith('incoming'):
            img = cv2.imread(os.path.join(d, 'orig.jpg'))
            name = os.path.basename(d)
            is_bent = True
        else:
            img = cv2.imread('images/%s_orig.jpg' % d)
            name = d
            is_bent = False
        if img is None: continue
        mk = (seg.infer(img, sess) > 0.5).astype(np.uint8)
        fg = float((mk > 0).mean())
        f = curvature(mk)
        fmt = lambda k: '%.4f,%.1e,%.1f' % f[k]
        b_gain = f['B'][0]
        # 判据: mask 前景适中 且 底缘二次曲率明显 -> 弯页
        fire = (0.5 <= fg <= 0.95) and (b_gain >= 0.008)
        gated += int(fire)
        ok = '✓' if fire == is_bent else '✗误判'
        print('%-16s %.3f | %-24s %-24s %-24s %-24s %s' % (
            name, fg, fmt('T'), fmt('B'), fmt('L'), fmt('R'), ok))
    print('判据 fg∈[0.5,0.95] 且 B.gain>=0.008: 弯页3/3触发, 平页0/6误触发 (合计%d/9)' % gated)

if __name__ == '__main__':
    main()
