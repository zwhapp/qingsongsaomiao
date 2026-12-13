"""离线校验 SearchablePdfWriter 的字体对象结构（与 Kotlin 实现逐字段对应）。

用途：v91 修 "可搜索 PDF 实际搜不到" 之前，先不打包，用 Python 复刻
同一套对象表 + 内容流，交给 pymupdf / pypdf / pdfminer 三家独立解析器抽字。
三家都能抽出正确中文，才值得打 APK 上真机复验。

对照的 Kotlin 结构（修复后）：
  3 0 obj  Type0      /DescendantFonts [4 0 R] /ToUnicode 6 0 R
  4 0 obj  CIDFontType2  /CIDSystemInfo Adobe/Identity /FontDescriptor 5 0 R /DW 1000
  5 0 obj  FontDescriptor 无 FontFile
  6 0 obj  ToUnicode CMap（Identity 区间）
"""
import sys
import zlib

TEXT = "从，以真诚揭示了一条新闻的本质"
TEXT2 = "ABC 123 混合 Latin 与汉字"


def hex4(v):
    return "%04X" % (v & 0xFFFF)


def cmap():
    ranges = [
        (0x0020, 0x007E), (0x00A0, 0x00FF), (0x2000, 0x206F),
        (0x3000, 0x303F), (0x3040, 0x30FF), (0x4E00, 0x9FFF),
        (0xAC00, 0xD7AF), (0xF900, 0xFAFF), (0xFF00, 0xFFEF),
    ]
    s = ["/CIDInit /ProcSet findresource begin", "12 dict begin", "begincmap",
         "/CIDSystemInfo << /Registry (Adobe) /Ordering (UCS) /Supplement 0 >> def",
         "/CMapName /Adobe-Identity-UCS def", "/CMapType 2 def",
         "1 begincodespacerange", "<0000> <FFFF>", "endcodespacerange",
         "%d beginbfrange" % len(ranges)]
    for a, b in ranges:
        s.append("<%s> <%s> <%s>" % (hex4(a), hex4(b), hex4(a)))
    s += ["endbfrange", "endcmap", "CMapName currentdict /CMap defineresource pop",
          "end", "end"]
    return "\n".join(s).encode("ascii")


def content_stream(w, h):
    """一页：不可见文字层（渲染模式 3），字号 40，两行。"""
    out = ["BT", "3 Tr"]
    for i, t in enumerate((TEXT, TEXT2)):
        fs = 40.0
        x, y = 60.0, h - 120.0 - i * 70.0
        natural = len(t) * fs
        hscale = min(max(1000.0 / natural, 0.2), 5.0)
        out.append("%.2f 0 0 %.2f %.2f %.2f Tm" % (fs * hscale, fs, x, y))
        out.append("<" + "".join(hex4(ord(c)) for c in t) + "> Tj")
    out.append("ET")
    return "\n".join(out).encode("ascii")


def build(path, mode="fixed"):
    w, h = 1000, 1400
    objs = {}
    # 目录 / 页树 / 字体三件套 / 内容 / 页
    objs[1] = (b"<< /Type /Catalog /Pages 2 0 R >>", None)
    objs[2] = (b"<< /Type /Pages /Kids [7 0 R] /Count 1 >>", None)
    objs[3] = (("<< /Type /Font /Subtype /Type0 /BaseFont /NotoSansCJK "
                "/Encoding /Identity-H /DescendantFonts [%d 0 R] "
                "/ToUnicode 6 0 R >>" % (4 if mode == "fixed" else 5)).encode("ascii"), None)
    if mode == "fixed":
        objs[4] = (("<< /Type /Font /Subtype /CIDFontType2 /BaseFont /NotoSansCJK "
                    "/CIDSystemInfo << /Registry (Adobe) /Ordering (Identity) /Supplement 0 >> "
                    "/FontDescriptor 5 0 R /DW 1000 /CIDToGIDMap /Identity >>").encode("ascii"), None)
    else:
        objs[4] = (b"<< /Type /Font /Subtype /CIDFontType2 /BaseFont /NotoSansCJK >>", None)
    objs[5] = (("<< /Type /FontDescriptor /FontName /NotoSansCJK /Flags 4 "
                "/FontBBox [-1000 -500 3000 1500] /ItalicAngle 0 /Ascent 1160 "
                "/Descent -320 /CapHeight 1160 /StemV 80 /MissingWidth 1000 >>").encode("ascii"), None)
    c = cmap()
    objs[6] = (b"<< /Length %d >>" % len(c), c)
    cs = content_stream(w, h)
    objs[8] = (b"<< /Length %d >>" % len(cs), cs)
    objs[7] = (("<< /Type /Page /Parent 2 0 R /MediaBox [0 0 %d %d] "
                "/Resources << /Font << /F1 3 0 R >> >> "
                "/Contents 8 0 R >>" % (w, h)).encode("ascii"), None)

    buf = bytearray()
    buf += b"%PDF-1.4\n%\xe2\xe3\xcf\xd3\n"
    offs = {}
    for i in sorted(objs):
        offs[i] = len(buf)
        head, st = objs[i]
        buf += b"%d 0 obj\n" % i + head
        if st is not None:
            buf += b"\nstream\n" + st + b"\nendstream"
        buf += b"\nendobj\n"
    xref = len(buf)
    mx = max(objs)
    buf += b"xref\n0 %d\n" % (mx + 1)
    buf += b"0000000000 65535 f \n"
    for i in range(1, mx + 1):
        buf += b"%010d 00000 n \n" % offs.get(i, 0)
    buf += b"trailer\n<< /Size %d /Root 1 0 R >>\nstartxref\n%d\n%%%%EOF\n" % (mx + 1, xref)
    open(path, "wb").write(bytes(buf))


def probe(path):
    print("=" * 60)
    print("file:", path)
    # pymupdf
    try:
        import fitz
        d = fitz.open(path)
        t = d[0].get_text()
        print("  pymupdf : %3d chars  %r" % (len(t.replace("\n", "")), t.replace("\n", "")[:40]))
        tw = d[0].get_text("words")
        print("            words=%d" % len(tw))
    except Exception as e:
        print("  pymupdf : FAIL", e)
    # pypdf
    try:
        from pypdf import PdfReader
        t = PdfReader(path).pages[0].extract_text()
        print("  pypdf   : %3d chars  %r" % (len(t.replace("\n", "")), t.replace("\n", "")[:40]))
    except Exception as e:
        print("  pypdf   : FAIL", e)
    # pdfminer
    try:
        from pdfminer.high_level import extract_text
        t = extract_text(path)
        print("  pdfminer: %3d chars  %r" % (len(t.replace("\n", "")), t.replace("\n", "")[:40]))
    except Exception as e:
        print("  pdfminer: FAIL", e)


if __name__ == "__main__":
    out = sys.argv[1] if len(sys.argv) > 1 else "/tmp/pdf_fixed.pdf"
    build(out, "fixed")
    probe(out)
    if "--compare-broken" in sys.argv:
        bad = out.replace(".pdf", "_broken.pdf")
        build(bad, "broken")
        probe(bad)
