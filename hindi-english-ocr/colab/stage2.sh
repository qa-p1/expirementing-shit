# after the big model's round 1: round 2 of the big model, with everything relabelled by its round-1 self
cd /content/ocr; while [ $(ps aux | grep -c '[o]ut /content/m1 ') -gt 0 ]; do sleep 2; done
for p in $(ps aux | grep '[p]seudo.py /content/m1' | awk '{print $2}'); do kill $p; done
mv data/hold/* data/shards/; cp /content/m1/ema.pt /content/teacher.pt; mkdir -p /content/m2
nohup python src/train.py --hf models/PP-OCRv6_medium_rec_st --init /content/teacher.pt --out /content/m2 --minutes $1 --px 3932160 --lr 6e-4 --warm 500 --steps 100000000 --workers 8 --eval_every 2000 --mix print_hi=1.8,font_hi=.8,print_en=1.2,font_en=.9,invoice=1,mixed=.5,random=.3,hand_hi=2.5,hand_en=3.4,cam_en=1.1,bentham=1.8,receipt=1.2,notes_en=2.5,notes_u=0,real_print=1.3,real_print_hi=.6,scene_hi=.05,skip=0,wild_hi=7,wild_u=0 > /content/m2/log.txt 2>&1 &
sleep 45; export HF=PP-OCRv6_medium_rec_st CONF=.9 REJ=1
python src/notes_label.py /content/teacher.pt x --test > /content/lt_n.log 2>&1; python src/notes_label.py /content/teacher.pt noteb > /content/l_n.log 2>&1
python src/pseudo.py /content/teacher.pt x y --test data/test/hand_hi_wild.parquet data/test/hand_hi_clean.parquet data/test/print_hi_word.parquet > /content/lt_f.log 2>&1
TARS='^0[0-7]' NP=5 python src/pseudo.py /content/teacher.pt /content/wild data/shards/wild_f > /content/l1_f.log 2>&1 &
TARS='^(08|09|1[0-6])' NP=5 python src/pseudo.py /content/teacher.pt /content/wild data/shards/wild_f > /content/l2_f.log 2>&1 &
sleep 5
while sleep 8; do for i in $(seq -w 0 16); do f=data/shards/wild_f_$i.json; [ -f $f ] && [ $(( $(date +%s) - $(stat -c %Y $f) )) -gt 4 ] && for o in data/shards/wild_?_$i.*; do case $o in *wild_f_*) ;; *) rm -f $o;; esac; done; done; n=$(ps aux | grep -c '[p]seudo.py /content/teacher'); [ $n = 0 ] && break; done; echo RELABELLED >> /content/l1_f.log
