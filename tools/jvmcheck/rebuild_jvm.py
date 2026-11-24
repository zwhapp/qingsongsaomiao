# -*- coding: utf-8 -*-
"""重建 InkSkewCore.kt：从 app 端源码把所有 SPECS 项及其依赖函数同步进 object InkSkew。"""
import io, os, re, subprocess
HERE = os.path.dirname(os.path.abspath(__file__))
PROJ = os.path.normpath(os.path.join(HERE, "..", ".."))
APP_DG = os.path.join(PROJ, "app", "src", "main", "java", "com", "openscan",
                      "docscan", "core", "DocumentGeometry.kt")
APP_EN = os.path.join(PROJ, "app", "src", "main", "java", "com", "openscan",
                      "docscan", "core", "ScanEnhancer.kt")
JVM = os.path.join(HERE, "src", "main", "kotlin", "InkSkewCore.kt")
SPY = os.path.join(HERE, "sync_skew.py")


def read(p):
    return io.open(p, encoding="utf-8").read()


def all_defs(src):
    """返回 {name: (kind, block_text)}。"""
    lines = src.splitlines()
    defs = {}
    i = 0
    while i < len(lines):
        line = lines[i]
        m = re.match(r"\s*(private\s+)?fun (\w+)\(", line)
        if m:
            name = m.group(2)
            depth = 0; started = False; block = []; j = i
            while j < len(lines):
                for ch in lines[j]:
                    if ch == "{": depth += 1; started = True
                    elif ch == "}": depth -= 1
                block.append(lines[j]); j += 1
                if started and depth == 0:
                    break
            if started and depth == 0:
                defs[name] = ("fn", "\n".join(block))
            i = j; continue
        m = re.match(r"\s*(private\s+)?data class (\w+)\(", line)
        if m:
            name = m.group(2)
            # 先配对主构造括号，找到构造结束行
            paren = line.count("(") - line.count(")")
            block = [line]; j = i + 1
            while j < len(lines):
                cur = lines[j]
                block.append(cur)
                paren += cur.count("(") - cur.count(")")
                j += 1
                if paren <= 0 and cur.lstrip().startswith(")"):
                    break
            # 构造结束行若以 '{' 结尾则有类体，继续数花括号到闭合
            last = block[-1]
            if last.rstrip().endswith("{"):
                depth = 1
                while j < len(lines):
                    cur = lines[j]
                    block.append(cur)
                    depth += cur.count("{") - cur.count("}")
                    j += 1
                    if depth <= 0:
                        break
            # 保留 app 端原始缩进（sync 逐字比对要求；顶层缩进不影响 Kotlin 编译）
            defs[name] = ("class", "\n".join(block))
            i = j; continue
        m = re.match(r"\s*(private\s+)?const val (\w+) = .+$", line)
        if m:
            defs[m.group(2)] = ("const", line.strip())
        i += 1
    return defs


def calls_in(block, known_names):
    """找出 block 中调用的 known_names 里的函数名。"""
    out = set()
    for n in known_names:
        if re.search(r"\b%s\s*\(" % re.escape(n), block):
            out.add(n)
    return out


def main():
    spy = read(SPY)
    specs = re.findall(r'\("(fn|class|const)", "([^"]+)"\)', spy)
    want = set(name for kind, name in specs)

    dg = read(APP_DG)
    en = read(APP_EN)
    defs_dg = all_defs(dg)
    defs_en = all_defs(en)
    # 合并，优先 DocumentGeometry（同名时）
    defs = {}
    defs.update(defs_en)
    defs.update(defs_dg)

    # 缺的函数：SPECS 里需要但 defs 没有的 —— 报错
    missing = [n for n in want if n not in defs]
    if missing:
        print("WARN not found in app sources:", missing)

    # 递归依赖闭包：从 want 出发，加入所有被调用的 app 端函数
    allnames = set(defs.keys())
    closure = set(want)
    changed = True
    while changed:
        changed = False
        for n in list(closure):
            if n not in defs: continue
            kind, block = defs[n]
            deps = calls_in(block, allnames)
            for d in deps:
                if d not in closure:
                    closure.add(d); changed = True

    # 从当前 HEAD 版本（干净骨架）重建：保留 head object 内的现有函数，
    # 追加 closure 中缺失的。为简单起见：直接生成全新的 object 内容 =
    # head 的 import 头 + object { 所有 closure 函数（按 defs 顺序） + head 里的非closure辅助 }
    head = subprocess.check_output(
        ["git", "show", "HEAD:tools/jvmcheck/src/main/kotlin/InkSkewCore.kt"],
        cwd=PROJ).decode("utf-8")
    # 提取 head 的 package/import 段（到 object InkSkew { 之前）
    hi = head.index("object InkSkew {")
    header = head[:hi]
    if "import kotlin.math.min" not in header:
        header += "import kotlin.math.min\n"
    header += "object InkSkew {\n"
    # head 里非 closure 的辅助函数（normalizeForSmoke / *ForTest）—— 保留
    hdefs = all_defs(head[hi:])
    extras = []
    for n, (kind, block) in hdefs.items():
        if n not in closure and ("ForTest" in n or n == "normalizeForSmoke"):
            extras.append(block)

    # maxShift 是 LineField/TwistField 类方法，data class block 已包含，不单独输出
    SKIP = {"maxShift"}
    ordered = [n for n in defs if n in closure and n not in SKIP]
    # LineField 历史上是顶层 data class（Main.kt 直接引用 LineField）；
    # TwistField/DewarpPlan/GlareInfo 在 object 内（Main.kt 用 InkSkew.TwistField）。
    inner_classes = []
    outer_classes = []
    fns = []
    for n in ordered:
        kind, block = defs[n]
        if kind == "class":
            if n == "LineField":
                outer_classes.append(block)
            else:
                inner_classes.append(block)
        else:
            fns.append(block)
    # test 包装函数（Main.kt 需要，暴露 private 函数）
    wrappers = """    /** 测试包装：暴露 private [removeBorderBands] 给桌面冒烟用例。 */
    fun removeBorderBandsForTest(binimg: Mat) = removeBorderBands(binimg)
    /** 测试包装：暴露 private [removeNoiseTail]。 */
    fun removeNoiseTailForTest(binimg: Mat) = removeNoiseTail(binimg)"""
    body = "\n\n".join(fns + inner_classes + extras + [wrappers])

    out = header + body + "\n}\n"
    for oc in outer_classes:
        out += "\n" + oc + "\n"
    with io.open(JVM, "w", encoding="utf-8") as f:
        f.write(out)
    print("rebuilt: %d closure items, %d inner classes, %d outer classes, %d extras" % (len(closure), len(inner_classes), len(outer_classes), len(extras)))
    print("closure:", sorted(closure))


if __name__ == "__main__":
    main()
