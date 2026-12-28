# waitdone.sh SESSION RUN : returns when RUN has written its last test
while sleep 60; do o=$(bash /home/user/ocr/colab/cb.sh $1 "grep -c EVAL_SMALLER /content/$2/log.txt; pgrep -f 'out /content/$2 ' | wc -l; grep -a img/s /content/$2/log.txt | tail -1" 30 2>/dev/null); n=$(echo "$o" | sed -n 2p); [ "$n" = 0 ] && { echo "$2 finished $(date -u +%T)"; echo "$o"; break; }; done
