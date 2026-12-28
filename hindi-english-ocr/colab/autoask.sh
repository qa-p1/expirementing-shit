# autoask.sh : while the photos are being cut into lines, keep sending new pieces to the teacher
cd /home/user/ocr; while :; do run=$(pgrep -fc '[r]edlines.py'); n=$(ls data/lines/ask_*.parquet | grep -oP 'ask_\K[0-9]+' | sort -n | tail -1); n=$((10#$n+1)); .venv/bin/python -I src/redpick.py $n
for f in $(ls data/lines/ask_*.parquet); do b=$(basename $f); grep -q "^$b$" data/lines/sent.txt 2>/dev/null && continue; for k in 1 2 3 4; do timeout 150 colab --auth adc upload -s big $f /content/t/$b 2>&1 | grep -q Uploaded && { echo $b >> data/lines/sent.txt; break; }; sleep 10; done; done
[ "$run" = 0 ] && { echo "$(date +%T) ALL SENT"; break; }; sleep 240; done
