# -*- coding: utf-8 -*-
"""校验 jvmcheck/InkSkewCore.kt 的三个被测函数与 app 端 DocumentGeometry.kt
中的同名函数**逐字一致**。不一致即退出码 1 —— 冒烟测试测的必须是真码。

用法：python sync_skew.py   （jvmcheck 的 gradle run 前自动调用，见 build 逻辑或手工跑）
"""
import io
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
APP_KT = os.path.normpath(os.path.join(HERE, "..", "..", "app", "src", "main",
                                       "java", "com", "openscan", "docscan",
                                       "core", "DocumentGeometry.kt"))
APP_ENH_KT = os.path.normpath(os.path.join(HERE, "..", "..", "app", "src", "main",
                                           "java", "com", "openscan", "docscan",
                                           "core", "ScanEnhancer.kt"))
JVM_KT = os.path.join(HERE, "src", "main", "kotlin", "InkSkewCore.kt")


def read(p):
    with io.open(p, encoding="utf-8") as f:
        return f.read()


def extract_function(src, name):
    """按 'fun name(' 行起点、花括号平衡取整个函数块（含函数签名行）。"""
    lines = src.splitlines()
    for i, line in enumerate(lines):
        if re.match(r"\s*(private\s+)?fun %s\(" % re.escape(name), line):
            depth = 0
            started = False
            block = []
            j = i
            while j < len(lines):
                for ch in lines[j]:
                    if ch == "{":
                        depth += 1
                        started = True
                    elif ch == "}":
                        depth -= 1
                block.append(lines[j])
                j += 1
                if started and depth == 0:
                    return "\n".join(block)
            raise RuntimeError("unbalanced braces in %s" % name)
    raise RuntimeError("function not found: %s" % name)


def extract_class(src, name):
    """按 'data class NAME(' 行起点取整个类块。

    ★ 不能只数花括号：无类体的 data class（如 DewarpPlan）第一个 '{' 出现在
      后面的函数里，会把整个函数误吞进类块。先配对主构造函数的括号，
      只有构造函数以 '{' 结尾（有类体）时才继续数花括号。
    """
    lines = src.splitlines()
    for i, line in enumerate(lines):
        if re.match(r"\s*(?:private\s+)?data class %s\(" % re.escape(name), line):
            block = [line]
            if line.rstrip().endswith("{"):
                depth = 1
                j = i + 1
                while j < len(lines):
                    block.append(lines[j])
                    depth += lines[j].count("{") - lines[j].count("}")
                    j += 1
                    if depth == 0:
                        return "\n".join(block)
                raise RuntimeError("unbalanced braces in class %s" % name)
            paren = line.count("(") - line.count(")")
            j = i + 1
            while j < len(lines):
                cur = lines[j]
                block.append(cur)
                paren += cur.count("(") - cur.count(")")
                if paren <= 0 and cur.lstrip().startswith(")"):
                    if not cur.rstrip().endswith("{"):
                        return "\n".join(block)
                    depth = 1
                    j += 1
                    while j < len(lines):
                        block.append(lines[j])
                        depth += lines[j].count("{") - lines[j].count("}")
                        j += 1
                        if depth == 0:
                            return "\n".join(block)
                    raise RuntimeError("unbalanced braces in class %s" % name)
                j += 1
            raise RuntimeError("unbalanced parens in class %s" % name)
    raise RuntimeError("class not found: %s" % name)


def extract_const(src, name):
    """按 'const val NAME = <字面量>' 提取整行。"""
    m = re.search(r"^\s*(?:private\s+)?const val %s = .+$" % re.escape(name),
                  src, re.M)
    if not m:
        raise RuntimeError("const not found: %s" % name)
    return m.group(0).strip()


# (源文件, 校验项列表)；函数按花括号平衡提取，常量按行提取
SPECS = [
    (APP_KT, [
        ("fn", "trimDarkEdgesRect"),
        # v1.5.40 斜边书沟清理（对标 WPS 右侧不缺字）
        ("fn", "deGutterCore"),
        ("fn", "robustSlope"),
        ("fn", "medianOf"),
        ("const", "SLANT_EDGE_BANDS"),
        ("const", "SLANT_EDGE_SCAN_FRAC"),
        ("const", "SLANT_EDGE_WHITE"),
        ("const", "SLANT_EDGE_INSET_FRAC"),
        ("const", "SLANT_EDGE_INSET_MIN"),
        ("const", "SLANT_EDGE_INSET_MAX"),
        ("const", "SLANT_PAPER_BASE"),
        ("const", "SLANT_GUTTER_PROBE_FRAC"),
        ("const", "SLANT_GUTTER_DARK_MAX"),
        ("const", "TRIM_ABS_MAX"),
        ("const", "TRIM_REL_DIFF"),
        ("const", "TRIM_BAND_DIV"),
        ("const", "TRIM_MAX_INSET_NUM"),
        ("const", "TRIM_KEEP_NUM"),
        ("fn", "estimateSkewFromGray"),
        ("fn", "textInkMask"),
        ("fn", "estimateOrientationFromGray"),
        ("fn", "projectionScore"),
        ("fn", "percentileLevel"),
        ("const", "ORI_TURN_RATIO"),
        ("const", "ORI_PORTRAIT_GUARD"),
        ("const", "ORI_EDGE_INSET_FRAC"),
        # P1 曲面展平纯几何
        ("fn", "dewarpParabolaField"),
        ("fn", "unwarpByField"),
        # v1.5.26 行基线纠偏/展平 + 书沟封边
        ("fn", "lineInkMask"),
        ("fn", "rowBands"),
        ("fn", "textColumnRange"),
        ("fn", "estimateLineField"),
        ("fn", "applyLineField"),
        ("fn", "paperColumnProfile"),
        ("fn", "findSeamColumn"),
        ("fn", "lineCurvatureScore"),
        ("const", "LINE_STRIPS"),
        ("const", "LINE_MAX_SHIFT_RATIO"),
        # v1.5.29 P2 梯形扭转 + 两程展平编排
        ("fn", "lineSlopes"),
        ("fn", "lineSlopeSpreadScore"),
        ("class", "TwistField"),
        ("class", "DewarpPlan"),
        ("fn", "planDewarp"),
        ("fn", "estimateTwistField"),
        # v1.5.45 全页线性梯度场（窄条件三重闸门）
        ("fn", "glyphSlopesK"),
        ("fn", "estimateFullPageTwist"),
        ("const", "FPG_MIN_RGAP"),
        ("const", "FPG_MIN_GRAD"),
        ("const", "FPG_MIN_HALF_SLOPE"),
        ("const", "FPG_MAX_SHIFT_RATIO"),
        ("const", "FPG_MIN_UNDERFIX"),
        ("const", "FPG_TARGET_SLOPE"),
        ("const", "FPG_MAX_GAIN"),
        ("fn", "applyLineTwist"),
        # 下半页分带角度表场（低维标定，单次 remap）
        ("fn", "estimateAngleBands"),
        ("fn", "angleBandSpread"),
        ("fn", "angleTableFromBands"),
        ("class", "AngleTableField"),
        ("const", "DW_ACCEPT_CURV_RATIO"),
        ("const", "DW_TWIST_TRIGGER"),
        ("const", "DW_TWIST_ACCEPT_RATIO"),
        ("const", "DW_TWIST_CURV_FACTOR"),
        ("const", "DW_TWIST_CURV_ABS"),
        ("const", "DW_TWIST_MAX_SHIFT_RATIO"),
        ("const", "DW_TWIST_R_MARGIN"),
        # P3 残余曲率细展平（对标 WPS 横平竖直）
        ("fn", "splitLongBandsK"),
        ("fn", "rowCurvatureProfileK"),
        ("fn", "rowCurvatureFixedK"),
        ("fn", "gaussSolve3"),
        ("fn", "polyfit3K"),
        ("fn", "polyval3K"),
        ("fn", "curvatureSplitK"),
        ("fn", "refineResidualCurvature"),
        ("fn", "applyCurvatureRemap"),
        ("const", "RC_MAX_SHIFT_RATIO"),
        ("const", "RC_MIN_IMPROVE"),
        ("const", "RC_MIN_CURV_PX"),
        ("const", "RC_MIN_CURV_SPAN_PX"),
        ("const", "RC_WORK_EDGE"),
        ("class", "LineSlopeK"),
        ("fn", "inkMaskLSK"),
        ("fn", "lineBandsLSK"),
        ("fn", "measureLineSlopeLSK"),
        ("fn", "polyfit2K"),
        ("fn", "lineStraighten"),
        ("fn", "applyLineStraighten"),
        ("const", "LS_MIN_ROWS"),
        ("const", "LS_RES_FLOOR"),
        ("const", "LS_MIN_K"),
        ("const", "LS_MAX_SHIFT_RATIO"),
    ]),
    (APP_ENH_KT, [
        ("fn", "binarizeBlackWhite"),
        ("fn", "sauvolaThreshold"),
        ("fn", "removeSmallComponents"),
        ("fn", "estimateStrokeWidth"),
        ("fn", "removeBorderBands"),
        ("fn", "removeSpeckleRows"),
        ("fn", "removeNoiseTail"),
        ("fn", "flattenResidual"),
        ("fn", "estimateBackgroundAt"),
        ("fn", "percentile"),
        ("fn", "eraseColoredInk"),
        ("fn", "filterColoredComponents"),
        ("fn", "eraseMaskedRegion"),
        ("const", "BIN_K_STRONG"),
        ("const", "BIN_K_WEAK"),
        ("const", "BIN_R"),
        ("const", "BIN_MIN_AREA"),
        ("const", "INNER_ARC_MIN_Y_RATIO"),
        ("const", "SPECK_TOP_FRAC"),
        ("const", "SPECK_HMAX"),
        ("const", "SPECK_WMIN"),
        ("const", "SPECK_FILL_MAX"),
        ("const", "TAIL_TEXT_H_FRAC"),
        ("const", "TAIL_TEXT_AREA_FRAC"),
        ("const", "TAIL_TEXT_FILL_MIN"),
        ("const", "TAIL_GAP_FRAC"),
        ("const", "TAIL_MIN_H_FRAC"),
        ("const", "TAIL_MAX_DENSITY"),
        ("const", "INK_CHROMA_THRESH"),
        ("const", "INK_SAT_THRESH"),
        ("const", "INK_VALUE_THRESH"),
        ("const", "INK_CLOSE_DIV"),
        ("const", "INK_MASK_DIL_DIV"),
        ("const", "INK_KEEP_AREA_BASE"),
        ("const", "INK_KEEP_FILL"),
        ("const", "INK_KEEP_ASPECT"),
        ("const", "BG_ESTIMATE_EDGE"),
        ("const", "BG_K_DIV"),
        ("const", "BG_K_MAX"),
        ("const", "BG_SIGMA_DIV"),
        ("const", "RESIDUAL_EDGE"),
        ("const", "RESIDUAL_K_DIV"),
        ("const", "RESIDUAL_K_MAX"),
        ("const", "RESIDUAL_SIGMA_DIV"),
        ("const", "RESIDUAL_MAX_GAIN"),
        ("const", "RESIDUAL_PAPER_PERCENTILE"),
        # P0 反光抑制
        ("fn", "suppressGlareCore"),
        ("fn", "glareMaskHistogram"),
        ("fn", "glarePercentile"),
        ("const", "GLARE_WORK_EDGE"),
        ("const", "GLARE_MINPOOL_KSIZE"),
        ("const", "GLARE_MINPOOL"),
        ("const", "GLARE_MIN_FRAC"),
        ("const", "GLARE_CLOSE_KSIZE"),
        ("const", "GLARE_OPEN_KSIZE"),
        ("const", "GLARE_FEATHER_SIGMA"),
        ("const", "GLARE_LO_Q"),
        ("const", "GLARE_HI_Q"),
        ("const", "GLARE_LO_VAL"),
        ("const", "GLARE_HI_VAL"),
        ("const", "GLARE_MIN_RANGE"),
        ("const", "GLARE_MAX_INK_FRAC"),
    ]),
]


def main():
    jvm = read(JVM_KT)
    ok = True
    for src_path, items in SPECS:
        app = read(src_path)
        tag = os.path.basename(src_path)
        for kind, name in items:
            if kind == "fn":
                a = extract_function(app, name)
                b = extract_function(jvm, name)
            elif kind == "class":
                a = extract_class(app, name)
                b = extract_class(jvm, name)
            else:
                a = extract_const(app, name)
                b = extract_const(jvm, name)
            if a == b:
                print("OK      %s (%s)" % (name, tag))
            else:
                ok = False
                print("DIFF    %s (%s)" % (name, tag))
                la, lb = a.splitlines(), b.splitlines()
                for k in range(max(len(la), len(lb))):
                    x = la[k] if k < len(la) else "<EOF>"
                    y = lb[k] if k < len(lb) else "<EOF>"
                    if x != y:
                        print("  app: %s" % x.strip())
                        print("  jvm: %s" % y.strip())
    if not ok:
        print("\n被测代码与 app 源不一致 —— 先把 app 端的改动原样同步到 InkSkewCore.kt")
        sys.exit(1)
    print("\nsync OK")


if __name__ == "__main__":
    main()
