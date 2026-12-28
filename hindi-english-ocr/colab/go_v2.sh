# go_v2.sh : machine 'big' is on -> guard, code, first data, start the trial; the rest of the data follows
cd /home/user/ocr; C="colab --auth adc"; K=/tmp/claude-0/s/202613888399/scratchpad/kit.part.; export S=big; $C usage | head -n 2
nohup setsid bash colab/guard2.sh big > logs/guard_v2.log 2>&1 &
bash colab/cb.sh big "nvidia-smi --query-gpu=name,memory.total --format=csv,noheader; nproc; free -g | sed -n 2p; df -h /content | tail -n 1; mkdir -p /content/in; pip install -q rapidfuzz 2>&1 | tail -n 1" 90
f(){ n=$(basename $1); for i in 1 2 3 4 5 6; do timeout 100 colab --auth adc upload -s big $1 /content/in/$n 2>&1 | grep -q Uploaded && { echo ok; return; }; sleep 3; done; echo FAIL $n; }; export -f f; ls $K* | xargs -P 5 -I{} bash -c 'f {}' | sort | uniq -c
sz=$(cat $K* | wc -c); bash colab/cb.sh big "cd /content/in; s=\$(cat kit.part.* | wc -c); echo kit $sz got \$s; [ \$s = $sz ] && cat kit.part.* | tar xzf - -C /content && rm kit.part.*; mkdir -p /content/ocr/data/shards; ls /content/ocr" 120
bash colab/cb.sh big "cp /content/ocr/colab/vmguard.py /content/; bash /content/ocr/colab/reguard.sh $(( $(date +%s) + 14000 ))" 60
: > logs/push_v2.log; nohup bash colab/push_v2.sh big > logs/push_v2.log 2>&1 &
until grep -q FIRSTDATA logs/push_v2.log; do sleep 3; done; g=$(bash colab/cb.sh big "nvidia-smi --query-gpu=name --format=csv,noheader" 40); M=105; echo "$g" | grep -q A100 && M=32; echo "$g" | grep -q T4 && { echo "T4: not worth it, stopping"; $C stop -s big; exit 1; }
bash colab/cb.sh big "cd /content/ocr && MB=1.2 bash colab/v2.sh v2a start_big.pt $M; sleep 40; tail -n 5 /content/v2a/log.txt; nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader" 120
echo "STARTED $(date +%T) for $M min"
