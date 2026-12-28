# after the big model's round 3: train Mini Pini Fast from the big model's soft answers
cd /content/ocr; while [ $(ps aux | grep -c '[o]ut /content/m4 ') -gt 0 ]; do sleep 2; done
for p in $(ps aux | grep '[p]seudo.py /content/teacher' | awk '{print $2}'); do kill $p; done
[ -s /content/m4/ema.pt ] || exit 1
cp /content/m4/ema.pt /content/teacher5.pt; mkdir -p /content/s3
nohup python src/train.py --hf models/PP-OCRv6_small_rec_st --init /content/s1_final.pt --teacher /content/teacher5.pt --out /content/s3 --minutes $1 --px 5200000 --lr 1.1e-3 --bb_lr .7 --warm 500 --steps 100000000 --workers 11 --eval_every 2500 --mix print_hi=2,font_hi=.8,print_en=1.3,font_en=.9,invoice=1,mixed=.5,random=.3,hand_hi=2.5,hand_en=5,gnhk=1.2,ht_hand=2.4,ht_print=.6,bentham=1.4,receipt=1.2,notes_en=2,notes_u=2.5,real_print=1.3,real_print_hi=1.2,scene_hi=.05,skip=0,wild_hi=4.5,wild_u=2.5,short=.5 > /content/s3/log.txt 2>&1 &
