# guard.sh NAME : stop the machine after ~12 min with the GPU idle, or after 150 min in any case
C="colab --auth adc"; n=$1; z=0; e=0; t0=$SECONDS
while sleep 170; do u=$(bash colab/cb.sh $n "nvidia-smi --query-gpu=utilization.gpu --format=csv,noheader,nounits -lms 700 & sleep 9; kill \$!" 60 2>/dev/null | grep -oE '^[0-9]+' | sort -n | tail -n 1)
 if [ -z "$u" ]; then e=$((e+1)); $C sessions 2>/dev/null | grep -q "No active" && { echo "$(date +%T) gone"; exit; }; else e=0; [ "$u" -lt 3 ] && z=$((z+1)) || z=0; fi
 echo "$(date +%T) util=$u idle=$z err=$e"; if [ $z -ge 4 ] || [ $e -ge 5 ] || [ $((SECONDS-t0)) -gt ${MAXS:-19500} ]; then echo STOPPING; $C stop -s $n; exit; fi; done
