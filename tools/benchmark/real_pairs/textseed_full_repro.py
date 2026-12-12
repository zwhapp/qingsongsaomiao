"""
完整复刻 TextSeedDetector.detectQuad 的 quad 生成链（合规版，无 ML，走文本种子）。
用于定位 app 输出黑三角：quad 顶点 vs expandQuad/clampQuad 后的实际 warp quad。
严格按 Kotlin 常量与步骤，便于两个变体对照。只读诊断，不改 app。
"""
import sys, math
import cv2, numpy as np

STROKE_THR = 20.0
DENSITY_THR = 12.0
BG_EST_SCALE = 0.15
PAPER_RATIO = 0.92
MIN_BLOCK_AREA = 0.004
MIN_REGION_AREA = 0.05
MIN_QUAD_AREA = 0.10
MAX_QUAD_AREA = 0.97
EPS_CANDIDATES = [0.02, 0.03, 0.045, 0.06]
SEAM_MIN_GAIN = 3.0
SEAM_MARGIN_RATIO = 0.06
SEAM_MARGIN_TIGHT = 0.03
SEAM_KEEP_RATIO = 0.03
SEAM_KEEP_TIGHT = 0.02
WORK_MAX_EDGE = 1200


def order_corners(P):
    P = [np.array(p, dtype=float) for p in P]
    bysum = sorted(range(4), key=lambda i: P[i][0] + P[i][1])
    tl, br = bysum[0], bysum[-1]
    rem = [i for i in range(4) if i not in (tl, br)]
    if len(rem) != 2:
        return None
    bydiff = sorted(rem, key=lambda i: P[i][1] - P[i][0])
    tr, bl = bydiff[0], bydiff[-1]
    if tr == bl:
        return None
    return np.array([P[tl], P[tr], P[br], P[bl]])


def dist(a, b):
    return math.hypot(a[0] - b[0], a[1] - b[1])


def diag_ratio(q):
    d1, d2 = dist(q[0], q[2]), dist(q[1], q[3])
    edges = [dist(q[i], q[(i + 1) % 4]) for i in range(4)]
    return min(d1, d2) / max(max(edges), 1e-6)


def dominant_text_rect(block_rows, image_area):
    if not block_rows:
        return None
    max_area = max(r[4] for r in block_rows)
    if max_area <= 0:
        return None
    keep = max(max_area * 0.40, image_area * MIN_BLOCK_AREA * 0.5)
    kept = [r for r in block_rows if r[4] >= keep]
    if not kept:
        return None
    x0 = min(r[0] for r in kept); y0 = min(r[1] for r in kept)
    x1 = max(r[0] + r[2] for r in kept); y1 = max(r[1] + r[3] for r in kept)
    if x1 <= x0 or y1 <= y0:
        return None
    return (x0, y0, x1, y1)


def expand_quad(q, rect, margin_ratio):
    pts = [p.copy() for p in q]
    x0, y0, x1, y1 = rect
    corners = [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]
    cx = sum(p[0] for p in pts) / 4.0
    cy = sum(p[1] for p in pts) / 4.0
    span = min(max(max(pts[1][0]-pts[0][0], pts[2][0]-pts[3][0]), 1.0),
               max(max(pts[3][1]-pts[0][1], pts[2][1]-pts[1][1]), 1.0))
    margin = span * margin_ratio
    moved = [p.copy() for p in pts]
    for _ in range(3):
        any_move = False
        for e in range(4):
            a = moved[e]; b = moved[(e + 1) % 4]
            nx, ny = b[1]-a[1], -(b[0]-a[0])
            L = math.hypot(nx, ny)
            if L < 1e-6:
                continue
            nx /= L; ny /= L
            if (((a[0]+b[0])/2.0-cx)*nx + ((a[1]+b[1])/2.0-cy)*ny) < 0:
                nx, ny = -nx, -ny
            max_dist = max((c[0]-a[0])*nx + (c[1]-a[1])*ny for c in corners)
            need = max_dist + margin
            if need > 0.5:
                moved[e] = np.array([a[0]+nx*need, a[1]+ny*need])
                moved[(e+1)%4] = np.array([b[0]+nx*need, b[1]+ny*need])
                any_move = True
        if not any_move:
            break
    for i in range(4):
        if moved[i][0] != pts[i][0]:
            moved[i] = np.array([pts[i][0], moved[i][1]])
    return np.array(moved)


def clamp_quad(q, w, h):
    return np.array([[min(max(p[0], 0), w-1), min(max(p[1], 0), h-1)] for p in q])


def quad_area(q):
    x = [p[0] for p in q]; y = [p[1] for p in q]
    return 0.5*abs(sum(x[i]*y[(i+1)%4]-x[(i+1)%4]*y[i] for i in range(4)))


def detect_full(path, verbose=True):
    im = cv2.imread(path)
    H, W = im.shape[:2]
    k = WORK_MAX_EDGE / max(W, H) if max(W, H) > WORK_MAX_EDGE else 1.0
    work = cv2.resize(im, None, fx=k, fy=k, interpolation=cv2.INTER_LINEAR) if k < 1 else im.copy()
    h, w = work.shape[:2]
    ia = w*h
    gray = cv2.cvtColor(work, cv2.COLOR_BGR2GRAY)

    ker = cv2.getStructuringElement(cv2.MORPH_RECT, (15, 15))
    bh = cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, ker)
    strokes = cv2.threshold(bh, STROKE_THR, 255, cv2.THRESH_BINARY)[1]
    density = cv2.GaussianBlur(strokes, (61, 61), 0)
    blocks = cv2.threshold(density, DENSITY_THR, 255, cv2.THRESH_BINARY)[1]
    ker = cv2.getStructuringElement(cv2.MORPH_RECT, (31, 31))
    blocks = cv2.morphologyEx(blocks, cv2.MORPH_CLOSE, ker)
    blocks = cv2.morphologyEx(blocks, cv2.MORPH_OPEN, ker)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(blocks, 8)
    block_rows = [stats[i].tolist() for i in range(1, n)
                  if stats[i, 4] >= ia*MIN_BLOCK_AREA and stats[i, 2] >= 10 and stats[i, 3] >= 6]
    if not block_rows:
        return None, dict(err='no text blocks')
    labs = [i for i in range(1, n) if stats[i, 4] >= ia*MIN_BLOCK_AREA and stats[i, 2] >= 10 and stats[i, 3] >= 6]
    text_mask = np.isin(labels, labs).astype(np.uint8)

    ew = max(int(w*BG_EST_SCALE), 8); eh = max(int(h*BG_EST_SCALE), 8)
    small = cv2.resize(gray, (ew, eh), interpolation=cv2.INTER_AREA)
    paper_small = cv2.dilate(small, cv2.getStructuringElement(cv2.MORPH_RECT, (9, 9)))
    paper_small = cv2.GaussianBlur(paper_small, (0, 0), 3)
    paper = cv2.resize(paper_small, (w, h), interpolation=cv2.INTER_LINEAR)
    pm = (gray.astype(np.float32) >= paper.astype(np.float32)*PAPER_RATIO).astype(np.uint8)
    n2, lab2, st2, _ = cv2.connectedComponentsWithStats(pm, 8)
    ov = np.bincount(lab2[text_mask > 0], minlength=n2)
    best, best_ov, region_row = -1, 0, None
    for i in range(1, n2):
        if st2[i, 4] < ia*MIN_REGION_AREA: continue
        if ov[i] > best_ov:
            best_ov, best = ov[i], i
    if best < 0:
        return None, dict(err='no paper region')
    region_row = st2[best].tolist()
    fg = (lab2 == best).astype(np.uint8)
    fg = cv2.morphologyEx(fg, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (11, 11)))
    cs, _ = cv2.findContours(fg, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    bc = max(cs, key=lambda c: cv2.contourArea(c))
    c2f = bc.reshape(-1, 2).astype(np.float32)
    peri = cv2.arcLength(c2f, True)
    quad, first_n, used_eps, rejected = None, 0, 0.0, []
    for eps in EPS_CANDIDATES:
        ap = cv2.approxPolyDP(c2f, eps*peri, True).reshape(-1, 2)
        first_n = len(ap)
        if first_n == 4:
            cand = order_corners(ap)
            if cand is not None and diag_ratio(cand) >= 0.6:
                quad, used_eps = cand, eps
                break
            elif cand is not None:
                rejected.append((eps, round(diag_ratio(cand), 3)))
    fallback = False
    if quad is None and 5 <= first_n <= 12:
        quad = order_corners(cv2.boxPoints(cv2.minAreaRect(c2f)))
        fallback = True
    if quad is None:
        return None, dict(err='no quad n=%d' % first_n)

    seed = dominant_text_rect(block_rows, ia)
    raw = expand_quad(quad, seed, 0.02) if seed else quad
    # 与 Kotlin 同步：垃圾 seed 占满图高 + quad 左上角贴顶 + expand 顶边越界 → 回退 raw
    bad = bool(seed and seed[1] <= h*0.01 and seed[3] >= h*0.98
               and quad[0][1] <= h*0.01 and raw[0][1] < -h*0.01)
    expanded = quad if bad else clamp_quad(raw, w, h)
    expanded = quad if quad_area(expanded) > ia*0.985 else expanded

    paper_right = region_row[0] + region_row[2]
    seed_right = (seed[2]) if seed else paper_right
    right_collapsed = False
    if paper_right >= w*0.97:
        # 简化：不做 seam 扫描（本页 seam 判据不影响右上角）；仅记录触发
        right_collapsed = True

    full_quad_work = expanded
    scale_x, scale_y = W/w, H/h
    full_quad_orig = full_quad_work.copy()
    full_quad_orig[:, 0] *= scale_x
    full_quad_orig[:, 1] *= scale_y

    dbg = dict(work=(w, h), orig=(W, H), first_n=first_n, used_eps=used_eps,
               rejected=rejected, fallback=fallback, seed=seed,
               quad_raw=quad.tolist(), expand_raw=raw.tolist(),
               expand_clamped=expanded.tolist(), full_quad_orig=full_quad_orig.tolist(),
               bad_seed_expand=bad,
               diag=round(diag_ratio(quad), 3), paper_right=paper_right,
               seed_right=seed_right, right_collapsed=right_collapsed)
    if verbose:
        for k2, v in dbg.items():
            print('  %-16s %s' % (k2, v))
    return full_quad_orig, dbg


def warp(path, quad, out_path):
    im = cv2.imread(path)
    tl, tr, br, bl = quad
    wt = int(max(dist(tl, tr), dist(bl, br)))
    ht = int(max(dist(tl, bl), dist(tr, br)))
    dst = np.array([[0, 0], [wt-1, 0], [wt-1, ht-1], [0, ht-1]], np.float32)
    out = cv2.warpPerspective(im, cv2.getPerspectiveTransform(np.array(quad, np.float32), dst),
                              (wt, ht), borderValue=(255, 255, 255))
    cv2.imwrite(out_path, out)
    return out


if __name__ == '__main__':
    p = sys.argv[1] if len(sys.argv) > 1 else 'incoming/batch_bent_book_02/orig.jpg'
    print('== %s ==' % p)
    q, dbg = detect_full(p)
    if q is None:
        print('DETECT FAIL', dbg); sys.exit(1)
    out = warp(p, q, '/tmp/b02_fullrepro.jpg')
    roi = cv2.cvtColor(out[:out.shape[0]//6, out.shape[1]*3//4:], cv2.COLOR_BGR2GRAY)
    print('warp size', out.shape[1], out.shape[0], '右上黑占比', round(float((roi < 80).mean()), 3))
