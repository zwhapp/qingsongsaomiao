# -*- coding: utf-8 -*-
"""统计真机导出的可搜索 PDF 里 ML Kit 文字层的中文字数。

用于 BW/灰度 A/B：字数来自产品自身的 OCR（ML Kit），不是 rapidocr 量尺，
因此不受整页检测漏框影响。

用法：
  python pdf_text_stats.py exports/pdf_b02_bw/doc.pdf
  python pdf_text_stats.py exports/pdf_*/doc.pdf --csv ab.csv
"""
import argparse
import glob
import json
import os
import re
import sys

from pypdf import PdfReader

CJK = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff]")


def stats(path):
    r = PdfReader(path)
    text = "\n".join((p.extract_text() or "") for p in r.pages)
    flat = re.sub(r"\s+", "", text)
    return dict(pdf=path, pages=len(r.pages), chars=len(flat),
                cjk=len(CJK.findall(flat)), text=flat)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("pdfs", nargs="+")
    ap.add_argument("--csv", default="")
    ap.add_argument("--show", type=int, default=0, help="打印前 N 字文本")
    args = ap.parse_args()

    paths = []
    for p in args.pdfs:
        paths.extend(sorted(glob.glob(p)))
    rows = []
    for p in paths:
        s = stats(p)
        rows.append(s)
        print(f"{os.path.relpath(p)}: {s['pages']}页 {s['chars']}字(中文字符{s['cjk']})")
        if args.show:
            print("   ", s["text"][:args.show])
    if args.csv:
        with open(args.csv, "w", encoding="utf-8-sig") as f:
            f.write("pdf,pages,chars,cjk\n")
            for s in rows:
                f.write(f"{s['pdf']},{s['pages']},{s['chars']},{s['cjk']}\n")
        print("wrote", args.csv)


if __name__ == "__main__":
    main()
