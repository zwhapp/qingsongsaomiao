#!/bin/bash
# 四边形检测诊断：安装 debug 包 → 逐张跑 action=quad → 拉回 <stem>_detect.txt
set -u
export MSYS_NO_PATHCONV=1
ADB="D:/Android/Sdk/platform-tools/adb.exe"
PKG="com.openscan.docscan.debug"
ACT="$PKG/com.openscan.docscan.DebugScanActivity"
ROOT="C:/Users/zwhco/WorkBuddy/2026-10-14-11-24-59/DocScanPro"
OUT="$ROOT/tools/benchmark/real_enhance2/emu"
DEV_DIR="/sdcard/Android/data/$PKG/files/scanout"
mkdir -p "$OUT"

echo "== adb =="
S=$($ADB get-state 2>/dev/null | tr -d '\r')
if [ "$S" != "device" ]; then
  $ADB reconnect offline >/dev/null 2>&1
  sleep 3
  $ADB wait-for-device
  S=$($ADB get-state 2>/dev/null | tr -d '\r')
fi
echo "state=$S"
[ "$S" = "device" ] || { echo "模拟器未就绪，退出"; exit 1; }

echo "== install =="
$ADB install -r -d "$ROOT/app/build/outputs/apk/debug/QingSongScan-v1.5.25-61-debug.apk" 2>&1 | tail -1

for n in p36.jpg p46.jpg; do
  stem="${n%.jpg}"
  echo "--- $n ---"
  $ADB shell am force-stop $PKG >/dev/null 2>&1
  $ADB shell rm -f "$DEV_DIR/${stem}_detect.txt" >/dev/null 2>&1
  $ADB logcat -c >/dev/null 2>&1
  $ADB shell am start -n $ACT --es asset "$n" --es action quad >/dev/null 2>&1
  for i in $(seq 1 20); do
    sleep 2
    sz=$($ADB shell "stat -c %s $DEV_DIR/${stem}_detect.txt 2>/dev/null || echo 0" | tr -d '\r')
    [ "$sz" != "0" ] && { echo "(ready ${i}x2s)"; break; }
  done
  $ADB pull "$DEV_DIR/${stem}_detect.txt" "$OUT/${stem}_detect.txt" >/dev/null 2>&1
  cat "$OUT/${stem}_detect.txt" 2>/dev/null || echo "!! 未取到检测结果"
done
echo "== done =="
