# addtight.sh : after the next test (its state is saved then) go on from there with the squeezed dates added
T=$(date +%s); while sleep 5; do [ $(stat -c %Y /content/v4/last.pt) -gt $T ] && grep -aq EVAL_SMALLER /content/v4/log.txt && break; done; sleep 8
for p in $(pgrep -f '^bash s5b[.]sh') $(pgrep -f 'out /content/v4 '); do kill $p; done; sleep 6
M=$(( ($(date -u -d '2026-12-29 00:45' +%s)-$(date +%s))/60 )); cd /content; XTRA=--resume PX=6000000 DEEP=6x336 bash v3r.sh v4 /content/v4e8.pt $M; setsid nohup bash s5b.sh 130 > s5chain.log 2>&1 & sleep 1; echo "RESTARTED $M $(date +%T)"
