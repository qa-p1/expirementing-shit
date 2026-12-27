# student.sh MIN : after the teacher ends, train the tiny model from its soft answers; relabel everything with the final teacher at the same time
cd /content/ocr; while [ $(ps aux | grep -c '[o]ut /content/m1 ') -gt 0 ]; do sleep 2; done
for p in $(ps aux | grep '[p]seudo.py /content/m1' | awk '{print $2}'); do kill $p; done
mv data/hold/* data/shards/; cp /content/m1/ema.pt /content/teacher.pt; mkdir -p /content/s2
nohup python src/train.py --hf models/PP-OCRv6_small_rec_st --init /content/s1_final.pt --teacher /content/teacher.pt --out /content/s2 --minutes $1 --px 5200000 --lr 1.1e-3 --bb_lr .7 --warm 500 --steps 100000000 --workers 9 --eval_every 2500 --mix print_hi=2,font_hi=.8,print_en=1.4,font_en=.8,invoice=1,mixed=.5,random=.25,hand_hi=2.5,hand_en=3.2,cam_en=1,notes_en=1,notes_u=2,real_print=1.4,real_print_hi=.6,scene_hi=.05,skip=0,wild_hi=4,wild_u=4 > /content/s2/log.txt 2>&1 &
sleep 60; export HF=PP-OCRv6_medium_rec_st CONF=.9 REJ=1
python src/pseudo.py /content/teacher.pt x y --test data/test/hand_hi_wild.parquet data/test/hand_hi_clean.parquet data/test/print_hi_word.parquet > /content/lt_f.log 2>&1
TARS='^0[0-7]' NP=5 python src/pseudo.py /content/teacher.pt /content/wild data/shards/wild_f > /content/l1_f.log 2>&1 &
TARS='^(08|09|1[0-6])' NP=5 python src/pseudo.py /content/teacher.pt /content/wild data/shards/wild_f > /content/l2_f.log 2>&1 &
sleep 5
while sleep 8; do for i in $(seq -w 0 16); do f=data/shards/wild_f_$i.json; [ -f $f ] && [ $(( $(date +%s) - $(stat -c %Y $f) )) -gt 4 ] && for o in data/shards/wild_?_$i.*; do case $o in *wild_f_*) ;; *) rm -f $o;; esac; done; done; n=$(ps aux | grep -c '[p]seudo.py /content/teacher'); [ $n = 0 ] && break; done; echo RELABELLED >> /content/l1_f.log
