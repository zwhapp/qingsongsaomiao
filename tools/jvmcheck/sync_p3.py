# -*- coding: utf-8 -*-
"""把 app 端新增的 P3 函数块逐字同步到 InkSkewCore.kt 的 object InkSkew 内（一次性工具）。"""
import io, os, re
HERE = os.path.dirname(os.path.abspath(__file__))
APP = os.path.normpath(os.path.join(HERE, "..", "..", "app", "src", "main",
                                    "java", "com", "openscan", "docscan",
                                    "core", "DocumentGeometry.kt"))
JVM = os.path.join(HERE, "src", "main", "kotlin", "InkSkewCore.kt")

FUNCS = ["splitLongBandsK", "rowCurvatureProfileK", "gaussSolve3",
         "polyfit3K", "curvatureSplitK", "refineResidualCurvature", "polyval3K"]
BLOCK_MARK = "    // ---- P3 残余曲率细展平（与 app 端逐字同步）----"


def extract_function(src, name):
    lines = src.splitlines()
    for i, line in enumerate(lines):
        if re.match(r"\s*(private\s+)?fun %s\(" % re.escape(name), line):
            depth = 0; started = False; block = []; j = i
            while j < len(lines):
                for ch in lines[j]:
                    if ch == "{": depth += 1; started = True
                    elif ch == "}": depth -= 1
                block.append(lines[j]); j += 1
                if started and depth == 0:
                    return "\n".join(block)
    raise RuntimeError("not found " + name)


def find_object_close(lines):
    """找 'object InkSkew {' 的闭合 '}' 行索引（用花括号平衡）。"""
    start = None
    for i, l in enumerate(lines):
        if re.match(r"object InkSkew \{", l):
            start = i; break
    if start is None:
        raise RuntimeError("object InkSkew not found")
    depth = 0; started = False
    for j in range(start, len(lines)):
        for ch in lines[j]:
            if ch == "{": depth += 1; started = True
            elif ch == "}": depth -= 1
        if started and depth == 0:
            return j
    raise RuntimeError("unbalanced object")


def main():
    with io.open(APP, encoding="utf-8") as f:
        app = f.read()
    with io.open(JVM, encoding="utf-8") as f:
        jvm = f.read()
    lines = jvm.splitlines()

    # 删除旧的 P3 块（从 mark 行到 refineResidualCurvature/polyval3K 结束）：
    # 简化：找到 mark 行，向后删除直到遇到 '}' 行且其后是顶层 data class 或 object 闭合。
    # 由于旧块插错位置（LineField 类体内），更稳妥的做法是从 mark 起删到
    # 最后一个 P3 函数 polyval3K 的闭合。用函数提取的方式定位结束。
    if BLOCK_MARK in jvm:
        si = next(i for i, l in enumerate(lines) if BLOCK_MARK.strip() in l.strip())
        # 找到 polyval3K 函数结束：从 si 开始花括号平衡累计，直到回到插入前深度
        # 直接找最后 P3 常量行之后的结构边界：RC_MIN_IMPROVE 之后的一行 '}'
        ci = next(i for i, l in enumerate(lines) if "const val RC_MIN_IMPROVE" in l)
        # 删除 si..ci（含），若 ci+1 是多余 '}' 则保留（可能是 LineField 的闭合）
        del lines[si:ci+1]

    jvm = "\n".join(lines)
    # 重新计算 object 闭合
    lines = jvm.splitlines()
    close_idx = find_object_close(lines)

    c1 = re.search(r"^\s*const val RC_MAX_SHIFT_RATIO = .+$", app, re.M).group(0).strip()
    c2 = re.search(r"^\s*const val RC_MIN_IMPROVE = .+$", app, re.M).group(0).strip()
    blocks = [extract_function(app, n) for n in FUNCS] + ["    " + c1, "    " + c2]
    chunk = BLOCK_MARK + "\n" + "\n\n".join(blocks) + "\n"
    lines.insert(close_idx, chunk)
    with io.open(JVM, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    print("synced", len(FUNCS), "functions + 2 consts into object InkSkew")


if __name__ == "__main__":
    main()
