#!/bin/bash
# 用 jvmcheck --refine 对 8 页历史 preenh + 新样本跑第三程，output 到 regress_out/
set -u
export MSYS_NO_PATHCONV=1
export JAVA_HOME="D:/Android/JDK17"
ROOT="C:/Users/zwhco/WorkBuddy/2026-10-14-11-24-59/DocScanPro"
JV="$ROOT/tools/jvmcheck"
OUT="$ROOT/tools/benchmark/real_20261121g/regress_out"
V75="$ROOT/tools/benchmark/real_20261120f"
mkdir -p "$OUT"
cd "$JV"
for pg in p36 p46 p47 p48 p58 p59 p60 p61 p62; do
  src="$V75/v75_${pg}_preenh.png"
  [ -f "$src" ] || src="$V75/v73new_${pg}_preenh.png"
  [ -f "$src" ] || continue
  line=$($ROOT/gradlew -q run --args="--refine $src $OUT/${pg}.png" -Dfile.encoding=UTF-8 2>/dev/null | grep -a "refine changedPixels")
  echo "$pg: $line"
done
