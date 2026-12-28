# hunt2.sh MAXMIN : keep asking for an L4, then an A100; arms the stop timer; stops anything that appears without a name
C="colab --auth adc"; m=$1; end=$((SECONDS+6600))
while [ $SECONDS -lt $end ]; do for g in L4 L4 A100; do
 o=$(timeout 150 $C new -s v2 --gpu $g 2>&1); if $C sessions 2>/dev/null | grep -q "v2"; then nohup setsid bash -c "sleep $((m*60)); $C stop -s v2" >/dev/null 2>&1 & echo "GOT $g $(date +%T)"; $C usage; exit 0; fi
 a=$($C usage 2>/dev/null | grep -oP 'Active assignments: \K\d+'); echo "$(date +%T) $g: $(echo "$o" | grep -oE 'HTTP [0-9]+|[Qq]uota[^.]*|[Uu]navailable[^.]*|not (entitled|eligible)[^.]*' | head -1) active=$a"; [ "${a:-0}" -gt 0 ] && { echo "SOMETHING RUNS WITHOUT A NAME"; $C sessions; exit 2; }; sleep 15; done; done; echo TIMEOUT; exit 1
