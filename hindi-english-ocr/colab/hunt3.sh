# hunt3.sh MAXMIN : ask for an L4 or A100, or pick up one the user starts in the browser; then start the trial at once. Never two machines.
C="colab --auth adc"; m=$1; end=$((SECONDS+7000)); export COLAB_CLI_ASSIGN_RETRIES=0; act(){ timeout 60 $C usage 2>/dev/null | grep -oP 'Active assignments: \K\d+'; }; k=0
arm(){ nohup setsid bash -c "sleep $((m*60)); colab --auth adc stop -s big" >/dev/null 2>&1 & echo "stop timer $!"; }
while [ $SECONDS -lt $end ]; do a=$(act)
 if [ "${a:-0}" -gt 0 ]; then sleep 4; ~/.local/share/uv/tools/google-colab-cli/bin/python colab/adopt.py big && { arm; echo "GOT the browser's machine $(date +%T)"; exec bash colab/go_v2.sh; }; fi
 g=$([ $((k%3)) = 2 ] && echo A100 || echo L4); k=$((k+1)); o=$(timeout 170 $C new -s big --gpu $g 2>&1)
 if timeout 60 $C sessions 2>/dev/null | grep -q big; then arm; [ "$(act)" -gt 1 ] && echo "WARNING two machines: $($C sessions)"; echo "GOT $g $(date +%T)"; exec bash colab/go_v2.sh; fi
 [ $((k%10)) = 1 ] && echo "$(date +%T) nothing free yet"; sleep 25; done; echo TIMEOUT; exit 1
