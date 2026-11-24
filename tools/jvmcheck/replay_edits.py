# -*- coding: utf-8 -*-
"""从 transcript 重放所有对 InkSkewCore.kt 的 Edit，重建文件到本次会话前状态。"""
import json, io, os, subprocess
P = 'C:/Users/zwhco/.workbuddy/projects/c-Users-zwhco-WorkBuddy-2026-10-14-11-24-59/bfbfc18d-648c-437d-9a60-01703c1ca172.jsonl'
TARGET = 'InkSkewCore.kt'
JVM = 'C:/Users/zwhco/WorkBuddy/2026-10-14-11-24-59/DocScanPro/tools/jvmcheck/src/main/kotlin/InkSkewCore.kt'

edits = []
with io.open(P, encoding='utf-8') as f:
    for line in f:
        try:
            o = json.loads(line)
        except Exception:
            continue
        if o.get('type') != 'function_call' or o.get('name') != 'Edit':
            continue
        args = o.get('arguments', '')
        if isinstance(args, str):
            try:
                args = json.loads(args)
            except Exception:
                continue
        if not isinstance(args, dict):
            continue
        fp = args.get('file_path', '') or args.get('target_file', '')
        if TARGET not in fp:
            continue
        edits.append((o.get('timestamp', 0), args))
print('found edits:', len(edits))

# 从 HEAD 恢复
head = subprocess.check_output(
    ['git', 'show', 'HEAD:tools/jvmcheck/src/main/kotlin/InkSkewCore.kt'],
    cwd='C:/Users/zwhco/WorkBuddy/2026-10-14-11-24-59/DocScanPro').decode('utf-8')
content = head

applied = 0
skipped = 0
for ts, args in edits:
    old = args.get('old_string', args.get('old_str', ''))
    new = args.get('new_string', args.get('new_str', ''))
    if not old:
        skipped += 1
        continue
    # replace_all
    allflag = args.get('replace_all', False)
    if old in content:
        content = content.replace(old, new) if allflag else content.replace(old, new, 1)
        applied += 1
    else:
        skipped += 1
print('applied:', applied, 'skipped:', skipped)
with io.open(JVM, 'w', encoding='utf-8') as f:
    f.write(content)
print('lines:', len(content.splitlines()))
# 检查关键函数
for k in ['deGutterCore', 'applyLineTwist', 'refineResidualCurvature', 'splitLongBandsK']:
    print(k, 'fun '+k+'(' in content)
