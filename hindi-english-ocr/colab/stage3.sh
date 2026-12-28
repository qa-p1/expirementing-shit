# big model round 3: much stronger handwriting variation + recombined lines, relabelled by its round-2 self
cd /content/ocr
for p in $(ps aux | grep '[o]ut /content/s2 ' | awk '{print $2}'); do kill $p; done; sleep 4
rm -f data/shards/bent_train_batch2_0.* data/shards/bent_train_batch2_1.*
python - <<'P'
import json
f='data/shards/gnhk.json'; j=json.load(open(f)); print(set(j['k'])); j['k']=['gnhk']*len(j['k']); json.dump(j,open(f,'w'),ensure_ascii=False)
P
cp /content/m2/ema.pt /content/teacher3.pt; mkdir -p /content/m3
nohup python src/train.py --hf models/PP-OCRv6_medium_rec_st --init /content/teacher3.pt --out /content/m3 --minutes $1 --px 3932160 --lr 7e-4 --warm 500 --steps 100000000 --workers 10 --eval_every 2000 --mix print_hi=2,font_hi=.8,print_en=1.2,font_en=.9,invoice=1,mixed=.5,random=.3,hand_hi=3,hand_en=5,gnhk=1.2,cam_en=2.2,bentham=2,receipt=1.2,notes_en=3,notes_u=0,real_print=1.3,real_print_hi=.6,scene_hi=.05,skip=0,wild_hi=5.5,wild_u=0 > /content/m3/log.txt 2>&1 &
sleep 30; export HF=PP-OCRv6_medium_rec_st CONF=.9 REJ=1
HF=models/PP-OCRv6_medium_rec_st python src/cuts.py /content/teacher3.pt gnhk iam_tr $(ls data/shards | grep -oE '^(cvl_1|bent_[a-z0-9_]+|gobo_0|noteb_[0-9]|ink_[0-9])\.npz' | sed 's/.npz//') > /content/cuts.log 2>&1
python src/pseudo.py /content/teacher3.pt x y --test data/test/hand_hi_wild.parquet data/test/hand_hi_clean.parquet > /content/lt_g.log 2>&1
TARS='^0[0-7]' NP=4 python src/pseudo.py /content/teacher3.pt /content/wild data/shards/wild_g > /content/l1_g.log 2>&1 &
TARS='^(08|09|1[0-6])' NP=4 python src/pseudo.py /content/teacher3.pt /content/wild data/shards/wild_g > /content/l2_g.log 2>&1 &
sleep 5
while sleep 8; do for i in $(seq -w 0 16); do f=data/shards/wild_g_$i.json; [ -f $f ] && [ $(( $(date +%s) - $(stat -c %Y $f) )) -gt 4 ] && for o in data/shards/wild_?_$i.*; do case $o in *wild_g_*) ;; *) rm -f $o;; esac; done; done; n=$(ps aux | grep -c '[p]seudo.py /content/teacher3'); [ $n = 0 ] && break; done; echo RELABELLED >> /content/l1_g.log
