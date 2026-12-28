# takeover2.sh : get a machine (A100, G4, after some tries L4), or take one started in the browser; send everything, check that the test step works, go on from the saved state; Fast follows
cd /home/user/ocr; S=/tmp/claude-0/s/202613888399/scratchpad; PY=$(head -1 $(which colab) | sed 's/#!//'); C="colab --auth adc"; END=$(date -u -d '2026-12-29 05:00' +%s); export COLAB_CLI_ASSIGN_RETRIES=0; k=0
while :; do n=$(timeout 25 $C usage 2>/dev/null | grep -oP 'Active assignments: \K\d+'); if [ "${n:-0}" -ge 1 ]; then timeout 25 $C sessions | grep -q '^\[fast\]' || $PY colab/adopt2.py fast; break; fi
 g=A100; [ $((k%3)) = 2 ] && g=G4; [ $k -ge ${TRY:-14} ] && g=L4; k=$((k+1)); o=$(timeout 100 $C new -s fast --gpu $g 2>&1 | tail -1 | cut -c1-90); echo "$(date -u +%T) $g $o"; sleep 6; done
timeout 25 $C usage; G=$(bash colab/cb.sh fast "nvidia-smi --query-gpu=name,memory.total --format=csv,noheader" 60); echo "$G"; echo "$G" | grep -qE "A100|L4|RTX|6000" || { echo "WRONG MACHINE"; exit 2; }
(setsid nohup bash -c "sleep $((END-$(date +%s)+300)); colab --auth adc stop -s fast" >/dev/null 2>&1 &)
bash colab/go5.sh fast $END; bash colab/cb.sh fast "mkdir -p /content/v4 /content/s4" 40
up(){ for i in 1 2 3 4 5; do timeout 90 $C upload -s fast $1 $2 2>&1 | grep -q Uploaded && return; done; echo "FAIL $2"; }; export -f up; export C
T=$S/lp; rm -rf $T; mkdir -p $T; split -b 40000000 -d runs/v4/last.pt $T/lp.; ls $T | xargs -P 8 -I{} bash -c "up $T/{} /content/in/{}"; rm -rf $T; H=$(md5sum runs/v4/last.pt | cut -c1-32)
up runs/v4/ema.pt /content/v4e8.pt; up runs/s4/ema.pt /content/s4/ema.pt; up colab/v3r.sh /content/v3r.sh; up colab/s5.sh /content/s5b.sh
bash colab/cb.sh fast "cd /content; cat in/lp.* > v4/last.pt; rm in/lp.*; md5sum v4/last.pt; cd ocr; python -c \"
import sys;sys.path.insert(0,'src');import torch;from train import Net,charset,evaluate,deepof
z=torch.load('/content/v4e8.pt',map_location='cpu')['ema'];n=Net('models/PP-OCRv6_medium_rec_st',len(charset())+1,deepof(z));n.load_state_dict(z);print('TESTSTEP',evaluate(n.cuda(),'.',charset(),'cuda',['hx_real']))\" 2>&1 | grep -v Loading | tail -3" 150 | tee $S/chk.txt; grep -q $H $S/chk.txt && grep -q TESTSTEP $S/chk.txt || { echo "CHECK FAILED, machine off"; $C stop -s fast; exit 3; }
M=$(( ($(date -u -d '2026-12-28 23:30' +%s)-$(date +%s))/60 )); PX=3932160; echo "$G" | grep -qE "A100|6000" && PX=9000000
bash colab/cb.sh fast "cd /content; XTRA=--resume PX=$PX DEEP=6x336 bash v3r.sh v4 /content/v4e8.pt $M; (setsid nohup bash s5b.sh 090 > s5chain.log 2>&1 &); sleep 70; grep -v Loading v4/log.txt | cut -c1-170 | tail -4; nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader" 150; echo "STARTED $M minutes, px $PX"; date -u +%T
pkill -f 'colab/keepf[.]sh'; pkill -f 'colab/guardf[.]sh'; (MAXS=$((END-$(date +%s))) setsid nohup bash colab/guardf.sh fast > logs/guard_a100.log 2>&1 &); (setsid nohup bash colab/keepf.sh v4 10 > logs/keep_v4f.log 2>&1 &); sleep 1; echo GUARDED
