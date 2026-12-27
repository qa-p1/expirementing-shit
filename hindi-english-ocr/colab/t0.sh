for p in $(ps aux | grep -E '[b]ake.sh|[t]each.py|[V]LLM' | awk '{print $2}'); do kill -9 $p; done; sleep 2
pip install -q rapidfuzz 2>&1 | tail -n 1
cd /content/ocr; rm -rf /content/exp0; for px in 6000000 ; do timeout 100 python src/train.py --root /content/ocr --out /content/exp0 --minutes 1.2 --steps 100000 --px $px --workers 11 --eval_every 100000 --mix print_hi=3,font_hi=1,print_en=1.7,font_en=1,invoice=1,mixed=.6,random=.25,hand_hi=4,hand_en=3,real_print=1.6,real_print_hi=.7,scene_hi=.05,skip=0 > /content/bench_$px.log 2>&1; done
