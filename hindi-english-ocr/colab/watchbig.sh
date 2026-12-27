C="colab --auth adc"; PY=/root/.local/share/uv/tools/google-colab-cli/bin/python; S=/tmp/claude-0/s/202613888399/scratchpad; t0=$SECONDS; got=
while [ $((SECONDS-t0)) -lt 3500 ]; do o=$($PY colab/adopt_big.py big 2>/dev/null | grep ADOPTED) && { got="$o"; break; }; sleep 6; done
[ -z "$got" ] && { echo TIMEOUT; exit 1; }
echo "$(date +%T) $got"; $C usage
tar czf $S/b4.tgz src colab data/test data/charset.txt data/hi.txt models/PP-OCRv6_small_rec_st models/PP-OCRv6_medium_rec_st; for i in 1 2 3; do timeout 150 $C upload -s big $S/b4.tgz /content/b4.tgz 2>&1 | grep Uploaded && break; done
bash colab/cb.sh big "nvidia-smi --query-gpu=name,memory.total --format=csv,noheader; nproc; free -g | sed -n 2p; mkdir -p /content/ocr && tar xzf /content/b4.tgz -C /content/ocr; pip install -q rapidfuzz 2>&1 | tail -n 1; cp /content/ocr/colab/vmguard.py /content/; bash /content/ocr/colab/reguard.sh $(date -d 'tomorrow 01:45' +%s)" 90
nohup setsid bash colab/guard2.sh big > logs/guard_big.log 2>&1 &
nohup setsid bash colab/pushbig.sh > logs/pushbig.log 2>&1 &
sleep 1; echo READY
