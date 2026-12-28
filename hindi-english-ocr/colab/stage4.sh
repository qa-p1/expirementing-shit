# big model round 4: thousands of new writers (HierText), words of one photo joined into lines, Hindi relabelled by round 3
cd /content/ocr; while [ $(ps aux | grep -c '[o]ut /content/m3b ') -gt 0 ]; do sleep 2; done
cp /content/m3b/ema.pt /content/teacher4.pt; mkdir -p /content/m4
nohup python src/train.py --hf models/PP-OCRv6_medium_rec_st --init /content/teacher4.pt --out /content/m4 --minutes $1 --px 3932160 --lr 6e-4 --warm 400 --steps 100000000 --workers 11 --eval_every 2000 --mix print_hi=2,font_hi=.8,print_en=1.2,font_en=.9,invoice=1,mixed=.5,random=.3,hand_hi=3,hand_en=5,gnhk=1.2,ht_hand=2.6,ht_print=.6,short=.5,bentham=1.6,receipt=1.2,notes_en=3,notes_u=0,real_print=1.3,real_print_hi=1.2,scene_hi=.05,skip=0,wild_hi=5.5,wild_u=0 > /content/m4/log.txt 2>&1 &
sleep 10; nohup setsid bash colab/student3.sh 80 > /content/st4.log 2>&1 &
sleep 35
export HF=PP-OCRv6_medium_rec_st CONF=.9 REJ=1
TARS='^0[0-7]' NP=4 python src/pseudo.py /content/teacher4.pt /content/wild data/shards/wild_h > /content/l1_h.log 2>&1 &
TARS='^(08|09|1[0-6])' NP=4 python src/pseudo.py /content/teacher4.pt /content/wild data/shards/wild_h > /content/l2_h.log 2>&1 &
sleep 5
while sleep 8; do for i in $(seq -w 0 16); do f=data/shards/wild_h_$i.json; [ -f $f ] && [ $(( $(date +%s) - $(stat -c %Y $f) )) -gt 4 ] && for o in data/shards/wild_?_$i.*; do case $o in *wild_h_*) ;; *) rm -f $o;; esac; done; done; n=$(ps aux | grep -c '[p]seudo.py /content/teacher4'); [ $n = 0 ] && break; done; echo RELABELLED >> /content/l1_h.log
