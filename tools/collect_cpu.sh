#!/usr/bin/env bash
# 采集 App 的 CPU 占用（含 :inference 子进程），默认每 2 秒采一次。
#
# 用法：
#   ./tools/collect_cpu.sh                        # 默认包名，采 60 秒
#   ./tools/collect_cpu.sh <包名> <秒数>
#   ADB="D:/Program Files/Android/SDK/platform-tools/adb.exe" ./tools/collect_cpu.sh
#
# 输出：cpu_<时分秒>.csv，列为 timestamp,pid,%cpu
# %CPU 是"占满一个核 = 100"的口径；双进程时主进程与 :inference 要各自成行、再相加。
set -u

PKG="${1:-com.example.facialrecognitionhuman}"
SECS="${2:-60}"
ADB="${ADB:-adb}"
OUT="cpu_$(date +%H%M%S).csv"

"$ADB" devices | grep -q "device$" || { echo "没有连接的设备"; exit 1; }

echo "timestamp,pid,cpu" > "$OUT"
echo "采样 $PKG 共 ${SECS}s -> $OUT"

end=$(( $(date +%s) + SECS ))
while [ "$(date +%s)" -lt "$end" ]; do
  # -o 指定列序；ARGS 含空格，所以只取 PID 与 %CPU
  "$ADB" shell top -b -n 1 -o PID,%CPU,ARGS 2>/dev/null \
    | grep "$PKG" \
    | awk -v t="$(date +%s)" 'NF>=2 { print t","$1","$2 }' >> "$OUT"
  sleep 2
done

echo "完成：$OUT"
echo "--- 汇总（各 pid 的平均/峰值 CPU%）"
awk -F, 'NR>1 { s[$2]+=$3; n[$2]++; if($3>m[$2]) m[$2]=$3 }
         END { for (p in s) printf "pid %s: 平均 %.1f%%  峰值 %.1f%%  样本 %d\n", p, s[p]/n[p], m[p], n[p] }' "$OUT"
