# up.sh NAME MAXMIN GPU [GPU...] : allocate first available, arm a local kill-timer, show rate
C="colab --auth adc"; n=$1; m=$2; shift 2
for g in "$@"; do $C sessions 2>/dev/null | grep -q "$n" && break; timeout 170 $C new -s $n --gpu $g 2>&1 | grep -q READY && { echo "GOT $g"; break; } || echo "no $g"; done
$C sessions | grep -q "$n" || { echo NONE; exit 1; }
nohup setsid bash -c "sleep $((m*60)); $C stop -s $n" >/dev/null 2>&1 & echo $! > /tmp/claude-0/s/202613888399/scratchpad/timer_$n; $C usage
