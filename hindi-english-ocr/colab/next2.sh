cd /content/ocr; while pgrep -f '[o]ut /content/s1 ' >/dev/null; do sleep 2; done
python - <<'P'
import json; p='data/shards/gnhk.json'; j=json.load(open(p)); j['k']=['cam_en' if k=='hand_en' else k for k in j['k']]; json.dump(j,open(p,'w'),ensure_ascii=False)
P
mkdir -p /content/m1; nohup python src/train.py --hf models/PP-OCRv6_medium_rec_st --out /content/m1 --minutes ${1:-150} --px 2600000 --lr 7e-4 --warm 500 --steps 100000000 --workers 9 --eval_every 1500 --mix print_hi=2,font_hi=.8,print_en=1.3,font_en=.8,invoice=.9,mixed=.5,random=.25,hand_hi=3,hand_en=3.2,cam_en=1,notes_en=2.5,real_print=1.4,real_print_hi=.6,scene_hi=.05,skip=0,wild_hi=6.5 > /content/m1/log.txt 2>&1 &
while pgrep -f 'src/pseudo.p[y]' >/dev/null; do sleep 2; done
f(){ CONF=.93 TARS="$1" NP=5 python src/pseudo.py /content/s1/last.pt /content/wild data/shards/wild_c > /content/lab_$2.log 2>&1; }
f '^0[0-7]' 4 & f '^(08|09|1[0-6])' 5 & 
while sleep 10; do for i in $(seq -w 0 16); do [ -f data/shards/wild_c_$i.json ] && [ $(( $(date +%s) - $(stat -c %Y data/shards/wild_c_$i.json) )) -gt 5 ] && rm -f data/shards/wild_[ab]_$i.*; done; grep -q LABELLED /content/lab_4.log && grep -q LABELLED /content/lab_5.log && break; pgrep -f 'src/pseudo.p[y]' >/dev/null || break; done; echo RELABELLED >> /content/lab_4.log
