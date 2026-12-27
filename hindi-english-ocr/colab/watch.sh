# wait for a GPU started in the browser, take it over, arm the guard, start work
C="colab --auth adc"; PY=/root/.local/share/uv/tools/google-colab-cli/bin/python; S=/tmp/claude-0/s/202613888399/scratchpad; t0=$SECONDS; got=
while [ $((SECONDS-t0)) -lt 7000 ]; do o=$($PY colab/adopt.py gpu 2>/dev/null | grep ADOPTED) && { got="$o"; break; }; sleep 7; done
[ -z "$got" ] && { echo TIMEOUT; exit 1; }
echo "$(date +%T) $got"; nohup setsid bash colab/guard.sh gpu > logs/guard.log 2>&1 &
tar czf $S/b3.tgz src colab data/test data/charset.txt models/PP-OCRv6_small_rec_st; for i in 1 2 3; do timeout 120 $C upload -s gpu $S/b3.tgz /content/b3.tgz 2>&1 | grep Uploaded && break; done
bash colab/cb.sh gpu "nvidia-smi --query-gpu=name,memory.total --format=csv,noheader; nproc; free -g | sed -n 2p; df -h /content | tail -n 1; mkdir -p /content/ocr && tar xzf /content/b3.tgz -C /content/ocr; cd /content; MODELS='Qwen/Qwen3-VL-8B-Instruct datalab-to/surya-ocr-2.5 datalab-to/chandra-ocr-2 altslate/indic-ocr-0.9b' nohup bash /content/ocr/colab/bake.sh > /content/bake.log 2>&1 & echo started" 90
$C usage
F=""; for n in $(ls data/shards/*.json | xargs -n1 basename | sed 's/.json//' | grep -vE 'syn_0(1[5-9]|[23])'); do F="$F data/shards/$n.bin data/shards/$n.npz data/shards/$n.json"; done
nohup bash colab/push.sh gpu a $F > logs/push_a.log 2>&1 &
sleep 1; echo READY
