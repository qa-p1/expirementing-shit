# finish.sh RUN HF CAP : wait for RUN's end, bring the model home, check the copy, STOP the GPU, then export + compress + score
r=$1; bash colab/waitend.sh $r > logs/finish_$r.log 2>&1; cat logs/finish_$r.log
for i in 1 2 3 4; do a=$(bash colab/cb.sh big "md5sum /content/$r/ema.pt" 40 | grep -oE '[0-9a-f]{32}' | head -1); b=$(md5sum runs/$r/final.pt | cut -c1-32); [ -n "$a" ] && [ "$a" = "$b" ] && break; timeout 170 colab --auth adc download -s big /content/$r/ema.pt runs/$r/final.pt >/dev/null 2>&1; done
echo "remote $a local $b"; if [ -n "$b" ]; then colab --auth adc stop -s big; sleep 5; colab --auth adc sessions; colab --auth adc usage | head -20; fi
