# -*- coding: utf-8 -*-
"""人工转录工作流：rapidocr 草稿 -> 人工核对修改 -> 写 gt_text_manual（唯一绝对 CER 真值）。

铁律：本脚本绝不用 rapidocr 结果自动填 gt_text_manual。
      人工必须亲自看 WPS 成品图、修改草稿、显式 commit 才写入。

用法：
  python transcribe.py list                  # 列出每组转录状态
  python transcribe.py drafts                # 为缺草稿的组生成 rapidocr 草稿
  python transcribe.py show pair10           # 显示某组的图路径+草稿(人工照图核对)
  python transcribe.py commit pair10 --file <人工改好的txt> --who <姓名>
  python transcribe.py verify                # 批量一致性校验已填转录
"""
import os
import sys
import argparse
from datetime import datetime

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pairlib as P


def status(man):
    filled = [s for s in man["samples"] if s.get("gt_text_manual", "").strip()]
    todo = [s for s in man["samples"] if not s.get("gt_text_manual", "").strip()]
    print("转录覆盖: %d/%d 已填, %d 待录" % (len(filled), len(man["samples"]), len(todo)))
    print("%-8s %-10s %-8s %-8s %-6s" % ("id", "scene", "草稿字数", "人工字数", "状态"))
    for s in man["samples"]:
        draft = ""
        if os.path.exists(P.draft_path(s["id"])):
            with open(P.draft_path(s["id"]), encoding="utf-8") as f:
                draft = f.read()
        manual = s.get("gt_text_manual", "")
        st = "已核对" if manual.strip() else "待转录"
        print("%-8s %-10s %-8d %-8d %-6s" %
              (s["id"], s.get("scene", "unknown"), len(draft), len(manual), st))
    return todo


def make_drafts(man):
    n = 0
    for s in man["samples"]:
        pid = s["id"]
        p = P.draft_path(pid)
        if os.path.exists(p):
            continue
        # 优先用 manifest 已存的 rapidocr 结果（同一来源、免重跑 OCR）
        draft = s.get("wps_text_ref", "")
        if not draft:
            w = __import__("cv2").imread(os.path.join(P.IMGDIR, "%s_wps.jpg" % pid))
            draft = P.ocr_text(w) if w is not None else ""
        with open(p, "w", encoding="utf-8") as f:
            f.write(draft)
        n += 1
        print("生成草稿 %s (%d字)" % (pid, len(draft)))
    print("新建草稿 %d 份。注意：草稿=rapidocr结果，不是人工真值。" % n)


def show(man, pid):
    s = next((x for x in man["samples"] if x["id"] == pid), None)
    if not s:
        print("无此组:", pid)
        return
    print("组:", pid, " 场景:", s.get("scene", "unknown"))
    print("原图:", os.path.join(P.IMGDIR, "%s_orig.jpg" % pid))
    print("WPS成品:", os.path.join(P.IMGDIR, "%s_wps.jpg" % pid))
    p = P.draft_path(pid)
    draft = open(p, encoding="utf-8").read() if os.path.exists(p) else ""
    print("\n--- rapidocr 草稿(仅起点,请照图核对) ---\n%s" % draft[:4000])
    print("\n操作：把草稿复制到文本文件，边看 WPS 成品图边核对修改，")
    print("      然后 python transcribe.py commit %s --file <改好的txt> --who <姓名>" % pid)


def consistency(manual, draft):
    """返回 (是否通过, 提示列表)。防漏录/防直接复制草稿。"""
    msgs = []
    a, b = P.norm_text(manual), P.norm_text(draft)
    if len(a) < 20:
        return False, ["人工转录仅 %d 字(<20)，疑似漏录" % len(a)]
    if draft and a == b:
        msgs.append("人工转录与 rapidocr 草稿完全一致——请确认是逐字核对过而非直接复制")
    if b:
        r = len(a) / len(b)
        if r < 0.4:
            msgs.append("人工转录字数仅为草稿的 %.0f%%，疑似大量漏录" % (r * 100))
        elif r > 2.0:
            msgs.append("人工转录字数达草稿的 %.0f%%，请确认没有粘入无关内容" % (r * 100))
    return (len(msgs) == 0), msgs


def commit(man, pid, path, who, force):
    s = next((x for x in man["samples"] if x["id"] == pid), None)
    if not s:
        print("无此组:", pid)
        return
    if not os.path.exists(path):
        print("文件不存在:", path)
        return
    with open(path, encoding="utf-8") as f:
        manual = f.read().strip()
    draft = ""
    if os.path.exists(P.draft_path(pid)):
        with open(P.draft_path(pid), encoding="utf-8") as f:
            draft = f.read()
    ok, msgs = consistency(manual, draft)
    for m in msgs:
        print("[校验]", m)
    if not ok and not force:
        print("一致性校验未过，未写入。人工确认无误后加 --force 提交。")
        return
    s["gt_text_manual"] = manual
    s["gt_text_manual_meta"] = dict(
        who=who or os.environ.get("USERNAME", "unknown"),
        date=datetime.now().strftime("%Y-%m-%d %H:%M"),
        status="reviewed_by_human",
        chars=len(manual),
    )
    man["n"] = len(man["samples"])
    P.save_manifest(man)
    print("已写入 %s 人工转录 (%d字, 录入人=%s)。" % (pid, len(manual), s["gt_text_manual_meta"]["who"]))


def verify(man):
    bad = 0
    for s in man["samples"]:
        manual = s.get("gt_text_manual", "")
        if not manual.strip():
            continue
        draft = ""
        if os.path.exists(P.draft_path(s["id"])):
            with open(P.draft_path(s["id"]), encoding="utf-8") as f:
                draft = f.read()
        ok, msgs = consistency(manual, draft)
        print("%-8s %s" % (s["id"], "OK" if ok else "WARN: " + "; ".join(msgs)))
        bad += 0 if ok else 1
    print("batch verify: %d 组需注意" % bad)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd")
    sub.add_parser("list")
    sub.add_parser("drafts")
    sub.add_parser("verify")
    sp = sub.add_parser("show"); sp.add_argument("pid")
    sp = sub.add_parser("commit")
    sp.add_argument("pid")
    sp.add_argument("--file", required=True)
    sp.add_argument("--who", default="")
    sp.add_argument("--force", action="store_true")
    args = ap.parse_args()

    man = P.load_manifest()
    if args.cmd == "list": status(man)
    elif args.cmd == "drafts": make_drafts(man)
    elif args.cmd == "verify": verify(man)
    elif args.cmd == "show": show(man, args.pid)
    elif args.cmd == "commit": commit(man, args.pid, args.file, args.who, args.force)
    else: ap.print_help()


if __name__ == "__main__":
    main()
