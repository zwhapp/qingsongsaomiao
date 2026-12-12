"""量化 U2Net mask 的纸缘形状: 每行左右缘 + 每列上下缘, 并与 app quad 对照.
纯离线诊断. 用法: py u2net_edge_measure.py incoming/batch_bent_book_03
"""
import sys, os, cv2, numpy as np

def edges(mask):
    H, W = mask.shape
    L = np.full(H, -1, int); R = np.full(H, -1, int)
    for y in range(H):
        xs = np.flatnonzero(mask[y])
        if len(xs):
            L[y] = xs[0]; R[y] = xs[-1]
    T = np.full(W, -1, int); B = np.full(W, -1, int)
    for x in range(W):
        ys = np.flatnonzero(mask[:, x])
        if len(ys):
            T[x] = ys[0]; B[x] = ys[-1]
    return L, R, T, B

def main():
    d = sys.argv[1] if len(sys.argv) > 1 else 'incoming/batch_bent_book_03'
    tag = os.path.basename(d.rstrip('/\\'))
    orig = cv2.imread(os.path.join(d, 'orig.jpg'))
    mask = cv2.imread('C:/tmp/%s_u2net_mask.jpg' % tag, cv2.IMREAD_GRAYSCALE) > 0
    H, W = mask.shape
    print('%s  img=%dx%d  fg=%.3f' % (tag, W, H, mask.mean()))
    L, R, T, B = edges(mask)
    print('\n--- 每行左右缘 (y / L / R / width) ---')
    for y in np.linspace(0, H - 1, 13).astype(int):
        print('y=%4d  L=%4d  R=%4d  w=%4d' % (y, L[y], R[y], R[y] - L[y]))
    print('\n--- 每列上下缘 (x / T / B / height) ---')
    for x in np.linspace(0, W - 1, 13).astype(int):
        print('x=%4d  T=%4d  B=%4d  h=%4d' % (x, T[x], B[x], B[x] - T[x]))
    # 稳健拟合: 取中段 10%~90% 的行/列, 线性+二次拟合边缘
    ys = np.arange(int(H * 0.08), int(H * 0.92))
    for name, arr in [('L(y)', L), ('R(y)', R)]:
        v = arr[ys].astype(float)
        c1 = np.polyfit(ys, v, 1)
        c2 = np.polyfit(ys, v, 2)
        r1 = np.sqrt(np.mean((np.polyval(c1, ys) - v) ** 2))
        r2 = np.sqrt(np.mean((np.polyval(c2, ys) - v) ** 2))
        print('%s  linear slope=%.5f rms=%.2f | quad rms=%.2f  (y顶=%.0f→%.0f 预测 %.0f→%.0f)' % (
            name, c1[0], r1, r2, ys[0], ys[-1], np.polyval(c1, ys[0]), np.polyval(c1, ys[-1])))
    xs = np.arange(int(W * 0.10), int(W * 0.90))
    for name, arr in [('T(x)', T), ('B(x)', B)]:
        v = arr[xs].astype(float)
        c1 = np.polyfit(xs, v, 1)
        c2 = np.polyfit(xs, v, 2)
        r1 = np.sqrt(np.mean((np.polyval(c1, xs) - v) ** 2))
        r2 = np.sqrt(np.mean((np.polyval(c2, xs) - v) ** 2))
        print('%s  linear slope=%.5f rms=%.2f | quad rms=%.2f  (x左=%.0f→%.0f 预测 %.0f→%.0f)' % (
            name, c1[0], r1, r2, xs[0], xs[-1], np.polyval(c1, xs[0]), np.polyval(c1, xs[-1])))

if __name__ == '__main__':
    main()
