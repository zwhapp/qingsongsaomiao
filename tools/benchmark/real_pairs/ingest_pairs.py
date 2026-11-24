# -*- coding: utf-8 -*-
"""新配对入库：incoming/<批次>/{orig.jpg,wps.jpg,meta.json} -> real_pairs/images + manifest。

用法：
  python ingest_pairs.py --dry-run     # 只检查不写入（先跑这个）
  python ingest_pairs.py               # 正式入库

每批一个子目录，meta.json 形如：
  {"scene":"bent","device":"iPhone15","light":"室内顶光","note":"书脊左弯"}

安全约束：
  - 配对 ORB inliers<8 (unmatched) 默认拒收，--force 才纳入并标注；
  - 与已有一致(shа256) 的页拒收，防重复页虚增样本/数据泄露；
  - 绝不写 gt_text_manual（人工转录只能由 transcribe.py 经人工核对写入）；
  - 只追加样本，不改动任何已有样本与原图。
"""
import os
import sys
import json
import shutil
import argparse
import cv2

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pairlib as P


def read_meta(d):
    p = os.path.join(d, "meta.json")
    if not os.path.exists(p):
        return {}, "缺少 meta.json"
    try:
        with open(p, encoding="utf-8") as f:
            m = json.load(f)
    except Exception as e:
        return {}, "meta.json 解析失败: %s" % e
    scene = str(m.get("scene", "")).strip().lower()
    if scene not in P.SCENES:
        return m, "scene 非法(%s)，应为 %s" % (scene, "/".join(P.SCENES))
    return m, None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true", help="只检查不写入")
    ap.add_argument("--force", action="store_true", help="纳入 unmatched 配对(仍标注)")
    args = ap.parse_args()

    man = P.load_manifest()
    existing = set()
    for s in man["samples"]:
        existing.add(s.get("orig_sha256"))
        existing.add(s.get("wps_sha256"))

    if not os.path.isdir(P.INCOMING):
        print("incoming 目录不存在:", P.INCOMING)
        return

    batches = sorted(d for d in os.listdir(P.INCOMING)
                     if os.path.isdir(os.path.join(P.INCOMING, d)) and not d.startswith("."))
    if not batches:
        print("incoming/ 下没有待入库批次。请按 README 放置 orig.jpg/wps.jpg/meta.json。")
        return

    added = 0
    for b in batches:
        d = os.path.join(P.INCOMING, b)
        op = os.path.join(d, "orig.jpg")
        wp = os.path.join(d, "wps.jpg")
        if not (os.path.exists(op) and os.path.exists(wp)):
            print("[跳过] %s: 缺 orig.jpg 或 wps.jpg" % b)
            continue
        meta, err = read_meta(d)
        if err:
            print("[跳过] %s: %s" % (b, err))
            continue

        o = cv2.imread(op)
        w = cv2.imread(wp)
        if o is None or w is None:
            print("[跳过] %s: 图片无法读取" % b)
            continue

        oh, ow = o.shape[:2]
        wh, ww = w.shape[:2]
        ohash, whash = P.sha256(op), P.sha256(wp)
        if ohash in existing or whash in existing:
            print("[跳过] %s: 与已有页重复(sha256 命中)" % b)
            continue

        # 先 OCR（供文本覆盖判据），再综合配对校验
        otext, wtext = P.ocr_text(o), P.ocr_text(w)
        verify = P.verify_same_page(o, w, otext, wtext)
        conf = verify["sift"]   # manifest 主字段=SIFT inliers
        if verify["level"] == "unmatched" and not args.force:
            print("[拒收] %s: 同一页判据不过(SIFT inl=%d, ORB inl=%d, 文本覆盖=%.0f%%)。"
                  "确认是同一页后用 --force 纳入。" %
                  (b, conf["inliers"], verify["orb"]["inliers"], verify["text_cover"] * 100))
            continue
        if verify["level"] == "weak":
            print("[警告] %s: 弱配对(SIFT inl=%d, 文本覆盖=%.0f%%)，只作整体观感、不逐像素对齐。" %
                  (b, conf["inliers"], verify["text_cover"] * 100))

        # 方向检测：成品应更亮(mean↑)、OCR 字数更多。反了就提示，不自动交换。
        om, wm = float(__import__("cv2").cvtColor(o, __import__("cv2").COLOR_BGR2GRAY).mean()), \
                 float(__import__("cv2").cvtColor(w, __import__("cv2").COLOR_BGR2GRAY).mean())
        if om > wm + 15 or len(otext) > len(wtext) * 1.5:
            print("[警告] %s: 方向疑似放反——orig.jpg 比 wps.jpg 更亮/读出更多字。"
                  "成品应更亮更清晰。确认后再入库(脚本不会自动交换)。" % b)

        pid = P.next_pair_id(man)
        print("[%s] %s -> %s  scene=%s  %dx%d->%dx%d  inl=%d(%s)  sharp=%.0f" %
              ("入库" if not args.dry_run else "预演", b, pid, meta.get("scene"),
               ow, oh, ww, wh, conf["inliers"], conf["level"], P.sharpness(o)))

        if args.dry_run:
            continue

        oname = "%s_orig.jpg" % pid
        wname = "%s_wps.jpg" % pid
        shutil.copy2(op, os.path.join(P.IMGDIR, oname))
        shutil.copy2(wp, os.path.join(P.IMGDIR, wname))
        # rapidocr 草稿：仅作人工转录起点，绝不写入 gt_text_manual
        draft = P.ocr_text(w)
        with open(P.draft_path(pid), "w", encoding="utf-8") as f:
            f.write(draft)
        man["samples"].append(dict(
            id=pid,
            source_dir="incoming/" + b,
            orig_file="orig.jpg",
            wps_file="wps.jpg",
            scene=meta.get("scene", "unknown"),
            note=meta.get("note", ""),
            device=meta.get("device", ""),
            light=meta.get("light", ""),
            orig_wh=[ow, oh], wps_wh=[ww, wh],
            sharpness=P.sharpness(o),
            pair_confidence=conf,
            orig_sha256=ohash, wps_sha256=whash,
            wps_text_ref=draft,
            wps_text_ref_source="rapidocr_on_wps_output",
            gt_text_manual="",            # 只能由人工转录填入
            gt_text_manual_meta=None,     # 录入人/日期/核对状态
            app_detect_files=[],
        ))
        man["n"] = len(man["samples"])
        P.save_manifest(man)
        existing.update([ohash, whash])
        added += 1

    print("\n完成：%s %d 组，当前数据集 n=%d" %
          ("预演可入库" if args.dry_run else "入库", added, man["n"]))


if __name__ == "__main__":
    main()
