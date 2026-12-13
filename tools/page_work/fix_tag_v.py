# -*- coding: utf-8 -*-
"""修落地页 tag 重复 v 前缀（显示 vv1.5.57）。幂等：已修则跳过。"""
import io
import os

FILES = [
    os.path.join(os.path.dirname(os.path.abspath(__file__)), "轻松扫描免费离线拍照扫描识别.html"),
    os.path.join(os.path.dirname(os.path.abspath(__file__)), "轻松扫描免费离线拍照扫描识别App.html"),
]

HELPER = "/* tag 已含 v 前缀，直接复用，避免出现 vv1.5.57 */\nfunction tagLabel(t){ t = t || ''; return t.charAt(0) === 'v' ? t : 'v' + t; }\n\n"

EDITS = [
    # 1) 插入辅助函数（锚点到 renderVersion 定义前）
    ("插入 tagLabel",
     "function renderVersion(d){",
     HELPER + "function renderVersion(d){"),

    # 2) 顶部导航
    ("navVer",
     "setText('navVer', latest ? 'v' + latest.tag + ' 已发布' : '查看 Releases');",
     "setText('navVer', latest ? tagLabel(latest.tag) + ' 已发布' : '查看 Releases');"),

    # 3) hero 副标题
    ("heroKicker",
     "? '开源项目 · GitHub 可查源码 · v' + latest.tag + ' 已发布'",
     "? '开源项目 · GitHub 可查源码 · ' + tagLabel(latest.tag) + ' 已发布'"),

    # 4) hero 下载按钮
    ("heroDownloadLabel",
     "setText('heroDownloadLabel', latest ? '下载 APK · v' + latest.tag : '下载 APK');",
     "setText('heroDownloadLabel', latest ? '下载 APK · ' + tagLabel(latest.tag) : '下载 APK');"),

    # 5) 下载区版本
    ("dlVer",
     "setText('dlVer', 'v' + latest.tag);",
     "setText('dlVer', tagLabel(latest.tag));"),

    # 6) 更新日志日期行
    ("clDate",
     "setText('clDate', 'v' + latest.tag + ' · 发布于 '",
     "setText('clDate', tagLabel(latest.tag) + ' · 发布于 '"),

    # 7) 历史版本 tag
    ("历史版本 tag",
     "'<div class=\"his-row\"><span class=\"tag\">v' + escapeHtml(rel.tag) + '</span>'",
     "'<div class=\"his-row\"><span class=\"tag\">' + escapeHtml(tagLabel(rel.tag)) + '</span>'"),

    # 8) 镜像卡片 tag
    ("镜像卡片 tag",
     "'<span class=\"go\">点击直接下载<span>v' + escapeHtml(latest.tag)",
     "'<span class=\"go\">点击直接下载<span>' + escapeHtml(tagLabel(latest.tag))"),
]

for path in FILES:
    src = open(path, "r", encoding="utf-8").read()
    name = os.path.basename(path)
    applied = 0
    for label, old, new in EDITS:
        if old not in src:
            if new in src:
                print("  [skip] %s :: %s (已是修复态)" % (name, label))
                continue
            raise SystemExit("  [FAIL] %s :: 找不到锚点 %s" % (name, label))
        src = src.replace(old, new, 1)
        applied += 1
    open(path, "w", encoding="utf-8", newline="\n").write(src)
    print("  [OK] %s 应用 %d 处" % (name, applied))

print("完成")
