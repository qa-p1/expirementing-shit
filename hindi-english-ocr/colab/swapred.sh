# swapdata.sh ENDTIME FASTMIN : at the next save, go on from there with the data now in the folder
T=$(date +%s); while sleep 3; do [ $(stat -c %Y /content/v4/last.pt) -gt $T ] && [ $(stat -c %Y /content/v4/ema.pt) -gt $T ] && break; done; sleep 6
for p in $(pgrep -f '^bash s5[bc][.]sh') $(pgrep -f 'out /content/v4 '); do kill $p; done; sleep 6; while pgrep -f 'out /content/v4 ' >/dev/null; do sleep 1; done
cd /content/ocr; rm -f data/shards/red_0*; timeout 150 python src/cuts.py /content/cutm.pt redb_00 redb_01 bill2_0 bill2_1 > /content/cuts.log 2>&1; echo CUTS $(ls data/shards | grep -c cut.json)
M=$(( ($(date -u -d "$1" +%s)-$(date +%s))/60 )); cd /content; XTRA=--resume PX=9000000 DEEP=6x336 bash v3r.sh v4 /content/v4e8.pt $M; setsid nohup bash s5c.sh $2 > s5chain.log 2>&1 & sleep 1; echo "RESTARTED $M $(date +%T)"
