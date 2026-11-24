#!/bin/bash
# 模拟器真实管线回归：一次启动处理多张图，结果从应用内部目录用 run-as 取回。
#
#   bash emu_run.sh                # 只跑四边形检测
#   bash emu_run.sh full           # 跑完整管线（输出 PNG）
#   bash emu_run.sh quad p36.jpg,p46.jpg
set -u
export MSYS_NO_PATHCONV=1
ADB="D:/Android/Sdk/platform-tools/adb.exe"
PKG="com.openscan.docscan.debug"
ACT="$PKG/com.openscan.docscan.DebugScanActivity"
ROOT="C:/Users/zwhco/WorkBuddy/2026-10-14-11-24-59/DocScanPro"
OUT="$ROOT/tools/benchmark/real_enhance2/emu"
APK="$ROOT/app/build/outputs/apk/debug/QingSongScan-v1.5.27-63-debug.apk"
mkdir -p "$OUT"

ACTION="${1:-quad}"
LIST="${2:-p36.jpg,p46.jpg}"

ensure_device() {
  local s
  s=$($ADB get-state 2>/dev/null | tr -d '\r')
  if [ "$s" != "device" ]; then
    $ADB reconnect offline >/dev/null 2>&1
    sleep 3
    $ADB wait-for-device >/dev/null 2>&1
    s=$($ADB get-state 2>/dev/null | tr -d '\r')
  fi
  echo "$s"
}

S=$(ensure_device)
echo "state=$S"
[ "$S" = "device" ] || { echo "模拟器未就绪，退出"; exit 1; }

echo "== install =="
$ADB install -r -d "$APK" 2>&1 | tail -1

echo "== clear old output =="
$ADB shell "run-as $PKG rm -rf files/scanout" >/dev/null 2>&1

echo "== launch action=$ACTION assets=$LIST =="
$ADB shell am force-stop $PKG >/dev/null 2>&1
$ADB logcat -c >/dev/null 2>&1
$ADB shell am start -n "$ACT" --es assets "$LIST" --es action "$ACTION" >/dev/null 2>&1

for i in $(seq 1 60); do
  sleep 4
  if $ADB shell "run-as $PKG ls files/scanout/_DONE" 2>/dev/null | grep -q _DONE; then
    echo "(finished after ${i}x4s)"
    break
  fi
done

echo "== pull =="
for f in $($ADB shell "run-as $PKG ls files/scanout" 2>/dev/null | tr -d '\r'); do
  $ADB exec-out "run-as $PKG cat files/scanout/$f" > "$OUT/$f" 2>/dev/null
  sz=$(stat -c %s "$OUT/$f" 2>/dev/null || echo 0)
  echo "  $f  $sz bytes"
done

echo "== detect results =="
for t in "$OUT"/*_detect.txt; do
  [ -f "$t" ] || continue
  echo "--- $(basename "$t")"
  cat "$t"
done
echo "== done =="
