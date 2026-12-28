# finish.sh RUN : when RUN ends, make sure its checkpoint is here (same md5), then stop the GPU
r=$1; while sleep 30; do o=$(bash colab/cb.sh big "echo N=\$(pgrep -fc '[o]ut /content/$r '); md5sum /content/$r/ema.pt" 30 2>/dev/null); n=$(echo "$o" | grep -oP 'N=\K[0-9]+'); [ "$n" = 0 ] || continue
 a=$(echo "$o" | grep -oE '^[0-9a-f]{32}'); for i in 1 2 3 4 5; do timeout 200 colab --auth adc download -s big /content/$r/ema.pt runs/$r/final.pt >/dev/null 2>&1; [ "$(md5sum runs/$r/final.pt | cut -c1-32)" = "$a" ] && break; sleep 5; done
 colab --auth adc download -s big /content/$r/log.txt runs/$r/log.txt >/dev/null 2>&1; echo "remote $a local $(md5sum runs/$r/final.pt | cut -c1-32)"; [ "$(md5sum runs/$r/final.pt | cut -c1-32)" = "$a" ] || { echo "COPY FAILED, not stopping"; exit 1; }
 colab --auth adc stop -s big 2>&1 | tail -n 1; sleep 5; colab --auth adc usage 2>&1 | tail -n 4; tail -n 2 runs/$r/log.txt | cut -c1-230; date +%T; exit; done
