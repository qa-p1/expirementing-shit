# relabel.sh STEP CONF TAG : when the teacher reaches STEP, relabel every real Hindi word with it and swap the new labels in
cd /content/ocr; while ! grep -q "EVAL $1 " /content/m1/log.txt; do sleep 5; done; sleep 8; cp /content/m1/ema.pt /content/m1_$1.pt; export HF=PP-OCRv6_medium_rec_st CONF=$2
python src/pseudo.py /content/m1_$1.pt x y --test data/test/hand_hi_wild.parquet data/test/hand_hi_clean.parquet > /content/lt_$3.log 2>&1
TARS='^0[0-7]' NP=5 python src/pseudo.py /content/m1_$1.pt /content/wild data/shards/wild_$3 > /content/l1_$3.log 2>&1 &
TARS='^(08|09|1[0-6])' NP=5 python src/pseudo.py /content/m1_$1.pt /content/wild data/shards/wild_$3 > /content/l2_$3.log 2>&1 &
sleep 5
while sleep 8; do for i in $(seq -w 0 16); do f=data/shards/wild_$3_$i.json; [ -f $f ] && [ $(( $(date +%s) - $(stat -c %Y $f) )) -gt 4 ] && for o in data/shards/wild_?_$i.*; do case $o in *wild_$3_*) ;; *) rm -f $o;; esac; done; done; n=$(ps aux | grep -c '[p]seudo.py /content/m1'); [ $n = 0 ] && break; done; echo RELABELLED >> /content/l1_$3.log
