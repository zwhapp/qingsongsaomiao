#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""把 app 端 DewarpGeometry.kt 原样同步进桌面 JVM 冒烟工程（仅改包名）。

目的与 sync_skew.py 同理：被测代码必须与 app 源文件逐字一致，否则"桌面过了
真机挂"或反之。这里只做 package 行替换，其余内容禁止改动。

用法：python sync_dewarp.py          # 校验并写入
      python sync_dewarp.py --check  # 只校验是否已同步
"""
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.normpath(os.path.join(
    HERE, '..', '..', 'app', 'src', 'main', 'java', 'com', 'openscan', 'docscan', 'core',
    'DewarpGeometry.kt'))
DST = os.path.join(HERE, 'src', 'main', 'kotlin', 'DewarpGeometry.kt')

HEADER = ("// ⚠️ 自动同步文件，勿手改。源：" +
          "app/src/main/java/com/openscan/docscan/core/DewarpGeometry.kt\n"
          "// 由 tools/jvmcheck/sync_dewarp.py 生成（仅替换 package 行）。\n")


def build():
    text = open(SRC, encoding='utf-8').read()
    if 'package com.openscan.docscan.core' not in text:
        raise SystemExit('源文件缺少预期 package 行，拒绝同步')
    body = text.replace('package com.openscan.docscan.core',
                        'package inkcheck', 1)
    return HEADER + body


def main():
    check = '--check' in sys.argv
    if not os.path.exists(SRC):
        raise SystemExit('源文件不存在：%s' % SRC)
    want = build()
    have = open(DST, encoding='utf-8').read() if os.path.exists(DST) else ''
    if check:
        if want == have:
            print('OK  已同步 (%d bytes)' % len(want))
            return 0
        print('DIFF 需要重新同步：python sync_dewarp.py')
        return 1
    if want == have:
        print('已是最新，无需写入 (%d bytes)' % len(want))
        return 0
    with open(DST, 'w', encoding='utf-8', newline='\n') as f:
        f.write(want)
    print('已写入 %s (%d bytes)' % (DST, len(want)))
    return 0


if __name__ == '__main__':
    sys.exit(main())
