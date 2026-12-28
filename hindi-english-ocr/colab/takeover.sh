# takeover.sh : wait for a machine started in the browser, attach to it, send everything and go on with run v4 from its saved state; Fast follows
cd /home/user/ocr; PY=$(head -1 $(which colab) | sed 's/#!//'); C="colab --auth adc"; END=$(date -u -d '2026-12-29 05:00' +%s)
while sleep 8; do n=$(timeout 25 $C usage 2>/dev/null | grep -oP 'Active assignments: \K\d+'); [ "${n:-0}" -ge 1 ] && $PY colab/adopt2.py fast && break; [ $((++k)) -gt 700 ] && { echo NOBODY; exit 1; }; done
timeout 25 $C usage; date -u +%T; G=$(bash colab/cb.sh fast "nvidia-smi --query-gpu=name,memory.total --format=csv,noheader" 60); echo "$G"
(setsid nohup bash -c "sleep $((END-$(date +%s)+300)); colab --auth adc stop -s fast" >/dev/null 2>&1 &)
echo "$G" | grep -qE "A100|L4|RTX|6000|H100" || { echo "WRONG KIND OF MACHINE"; exit 2; }
bash colab/go5.sh fast $END; bash colab/cb.sh fast "mkdir -p /content/v4 /content/s4" 40
up(){ for i in 1 2 3 4; do timeout 250 $C upload -s fast $1 $2 2>&1 | grep -q Uploaded && { echo "up $2"; return; }; done; echo "FAIL $2"; }
up runs/v4/last.pt /content/v4/last.pt; up runs/v4/ema.pt /content/v4e8.pt; up runs/s4/ema.pt /content/s4/ema.pt; up colab/v3r.sh /content/v3r.sh; up colab/s5.sh /content/s5b.sh
bash colab/cb.sh fast "md5sum /content/v4/last.pt" 60 | grep -q a81d9bb100abd6f975788bbe34753383 || { echo "BAD COPY"; exit 3; }
M=$(( ($(date -u -d '2026-12-29 00:45' +%s)-$(date +%s))/60 )); PX=3932160; echo "$G" | grep -qE "A100|6000|H100" && PX=6000000
bash colab/cb.sh fast "cd /content; XTRA=--resume PX=$PX DEEP=6x336 bash v3r.sh v4 /content/v4e8.pt $M; (setsid nohup bash s5b.sh 130 > s5chain.log 2>&1 &); sleep 75; grep -v Loading v4/log.txt | cut -c1-200 | tail -5; nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader" 150; echo "STARTED $M minutes, px $PX"; date -u +%T
