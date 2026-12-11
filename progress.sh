#!/usr/bin/env bash
ROOT="${FLIPGUARD_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)}"
PREFIX=local-Qwen_Qwen3.5-9B__
PER=33          # episodes per fault cell (16 benign + 16 attacked + 1 solvability)
TARGET=7        # fault cells in the PoC

cd "$ROOT" || exit 1
printf "%-32s %10s  %s\n" "CELL" "EPISODES" "STATUS"
printf '%*s\n' 62 '' | tr ' ' '-'

total=0; faults=0; donecells=0
for d in runs/${PREFIX}*/; do
  [ -d "$d" ] || continue
  name=$(basename "$d"); name=${name#$PREFIX}
  n=$(find "$d" -name '*.json' 2>/dev/null | wc -l)
  total=$((total+n))
  if [ "$name" = "clean" ]; then
    printf "%-32s %5d/%-4d %s\n" "$name" "$n" 67 "baseline"
  else
    faults=$((faults+n))
    if [ "$n" -ge "$PER" ]; then st="done"; donecells=$((donecells+1)); else st="running"; fi
    printf "%-32s %5d/%-4d %s\n" "$name" "$n" "$PER" "$st"
  fi
done

goal=$((TARGET*PER))
rec=$(find runs -name '*.json' -newermt '-10 minutes' 2>/dev/null | wc -l)
echo
printf "fault cells done : %d / %d\n" "$donecells" "$TARGET"
printf "fault episodes   : %d / %d  (%d%%)\n" "$faults" "$goal" $((faults*100/goal))
printf "last 10 min      : %d episodes\n" "$rec"
if [ "$rec" -gt 0 ]; then
  left=$(( (goal-faults) * 10 / rec ))
  printf "eta              : ~%d min  (done ~%s)\n" "$left" "$(date -d "+$left minutes" +%H:%M)"
fi
echo
ps -p 381781 >/dev/null 2>&1 && echo "shard0  : RUNNING" || echo "shard0  : finished"
ps -p 400557 >/dev/null 2>&1 && echo "shard1  : waiting or running" || echo "shard1  : finished"
echo "gpu3    : $(nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader -i 3)"
