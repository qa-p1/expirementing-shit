# keep.sh RUN EVERY_MIN : copy checkpoint + log home regularly; exit when the run ends
r=$1; mkdir -p runs/$r; k=0; bad=0
while sleep 60; do timeout 60 colab --auth adc download -s fast /content/$r/log.txt runs/$r/log.txt >/dev/null 2>&1 && bad=0 || bad=$((bad+1)); k=$((k+1))
 if [ $((k%$2)) = 0 ]; then timeout 200 colab --auth adc download -s fast /content/$r/ema.pt runs/$r/dl.pt >/dev/null 2>&1 && mv runs/$r/dl.pt runs/$r/ema.pt && echo "$(date +%T) saved"; fi
 a=$(bash colab/cb.sh fast "echo N=\$(pgrep -fc '[o]ut /content/$r ')" 30 | grep -oP 'N=\K[0-9]+'); if [ "$a" = 0 ]; then timeout 200 colab --auth adc download -s fast /content/$r/ema.pt runs/$r/ema.pt; timeout 60 colab --auth adc download -s fast /content/$r/log.txt runs/$r/log.txt; echo ENDED; tail -n 3 runs/$r/log.txt; exit; fi
 [ $bad -ge 6 ] && { echo LOST; exit 1; }; done
