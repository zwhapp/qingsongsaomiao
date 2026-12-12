# -*- coding: utf-8 -*-
"""逐行 diff：OCR 输出 vs GT，定位丢字/错字集中在哪些行、图上哪个坐标。

用途：CER 只给总数，看不到失败模式。此脚本把每行 OCR 文本映射到 GT 中的位置，
标出 (a) 完全没检出的 GT 段 (b) 检出但错字多的行。只做诊断，不进包。

用法：
  python ocr_line_diff.py --img <真机导出jpg> --id pair10 [--draw <输出标注图>]
"""
import argparse
import json
import os
import sys
import difflib

import cv2

HERE = os.path.dirname(os.path.abspath(__file__))
BENCH = os.path.dirname(HERE)
sys.path.insert(0, BENCH)
from ocr_util import ocr_lines, normalize, cer  # noqa: E402


def gt_for(pid):
    m = json.load(open(os.path.join(HERE, "manifest.json"), encoding="utf-8"))
    for s in m["samples"]:
        if s["id"] == pid:
            return s.get("gt_text_manual") or ""
    raise KeyError(pid)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--img", required=True)
    ap.add_argument("--id", required=True)
    ap.add_argument("--draw", default="")
    args = ap.parse_args()

    img = cv2.imread(args.img)
    if img is None:
        raise SystemExit("cannot read " + args.img)
    lines = ocr_lines(img, min_score=0.5)
    gt = normalize(gt_for(args.id))

    # 逐行按 GT 顺序拼接（rapidocr 检测顺序即阅读顺序，正文页成立）
    hyp_parts = [normalize(t) for t, _, _ in lines]
    hyp = "".join(hyp_parts)

    print(f"=== {args.id}  GT={len(gt)}字  OCR={len(hyp)}字  lines={len(lines)}  CER={cer(gt,hyp):.4f} ===")

    # 字符级 diff 得到 GT 上每个字符的命中情况
    sm = difflib.SequenceMatcher(None, gt, hyp, autojunk=False)
    ops = sm.get_opcodes()

    # 把每行 OCR 在 hyp 中的 [start,end) 映射到 GT 的覆盖区间与正确率
    cursor_h = 0
    row = []
    for idx, (t, score, box) in enumerate(lines):
        hlen = len(hyp_parts[idx])
        hs, he = cursor_h, cursor_h + hlen
        cursor_h = he
        # 该行在 hyp 区间内：equal 段算对，replace/insert 段算错。
        # 注意不要用区间占比折算 matched——replace 段里 hyp 的字符就是错的。
        matched = deleted = inserted = 0
        for tag, i1, i2, j1, j2 in ops:
            o1, o2 = max(j1, hs), min(j2, he)
            if o1 >= o2:
                continue
            n = o2 - o1
            if tag == "equal":
                matched += n
            elif tag == "delete":
                deleted += n
            elif tag == "replace":
                # replace(i1:i2 -> j1:j2)：hyp 侧 n 个字符全算错，
                # GT 侧按比例估删除量（仅用于统计，不影响 err 主口径）
                inserted += n
                deleted += max(0, i2 - i1 - (j2 - j1))
            else:  # insert
                inserted += n
        err = inserted + deleted
        ys = [p[1] for p in box]
        xs = [p[0] for p in box]
        row.append(dict(i=idx, y=int(min(ys)), x=int(min(xs)),
                        h=int(max(ys) - min(ys)), w=int(max(xs) - min(xs)),
                        text=t, score=round(float(score), 2),
                        chars=hlen, matched=matched, deleted=deleted,
                        inserted=inserted, err=err))

    # 未覆盖的 GT 段（整行漏检）
    matched_gt = set()
    for tag, i1, i2, j1, j2 in ops:
        if tag == "equal":
            matched_gt.update(range(i1, i2))
    missing_runs = []
    run = []
    for i in range(len(gt)):
        if i not in matched_gt:
            run.append(i)
        elif run:
            missing_runs.append((run[0], run[-1] + 1))
            run = []
    if run:
        missing_runs.append((run[0], run[-1] + 1))
    missing_runs = [(a, b, gt[a:b]) for a, b in missing_runs if b - a >= 2]

    print("\n--- 逐行（按图 y 排序）---")
    print(f"{'y':>5} {'x':>5} {'字':>3} {'对':>3} {'错':>3} {'分':>4}  文本")
    for r in sorted(row, key=lambda z: z["y"]):
        print(f"{r['y']:5d} {r['x']:5d} {r['chars']:3d} {r['matched']:3d} {r['err']:3d} {r['score']:4.2f}  {r['text'][:44]}")

    print(f"\n--- GT 中未命中段（>=2字，疑整行/半行漏检）共{len(missing_runs)}段 ---")
    for a, b, s in missing_runs[:30]:
        print(f"  GT[{a}:{b}] {s[:60]}")

    if args.draw:
        out = img.copy()
        for r in row:
            if r["err"] >= 3:  # 错字多的行标红，正常行标绿
                color = (0, 0, 230)
            else:
                color = (0, 200, 0)
            ys = [p[1] for p in lines[r["i"]][2]]
            xs = [p[0] for p in lines[r["i"]][2]]
            pts = [[int(x), int(y)] for x, y in zip(xs, ys)]
            cv2.polylines(out, [__import__("numpy").array(pts, dtype=__import__("numpy").int32)],
                          True, color, 3)
            cv2.putText(out, f"e{r['err']}", (r["x"], max(20, r["y"] - 6)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
        cv2.imwrite(args.draw, out)
        print("\n标注图:", args.draw)


if __name__ == "__main__":
    main()
