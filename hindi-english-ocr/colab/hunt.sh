# hunt.sh NAME MAXMIN GPUS... : cycle through better GPUs until one is free, then arm kill-timer and exit
C="colab --auth adc"; n=$1; m=$2; shift 2; end=$((SECONDS+6900))
while [ $SECONDS -lt $end ]; do for g in "$@"; do
 o=$(timeout 200 $C new -s $n --gpu $g 2>&1); if echo "$o" | grep -q READY; then nohup setsid bash -c "sleep $((m*60)); $C stop -s $n" >/dev/null 2>&1 & echo $! > /tmp/claude-0/s/202613888399/scratchpad/timer_$n; echo "GOT $g $(date +%T)"; $C usage; exit 0; fi
 echo "$(date +%T) $g: $(echo "$o" | grep -oE 'HTTP [0-9]+|[Qq]uota[^.]*|not (entitled|eligible)[^.]*' | head -1)"; done; sleep 20; done; echo TIMEOUT; exit 1
