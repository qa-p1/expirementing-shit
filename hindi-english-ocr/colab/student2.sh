# after the big model's round 2: train Mini Pini Fast from the big model's soft answers
cd /content/ocr; while [ $(ps aux | grep -c '[o]ut /content/m2 ') -gt 0 ]; do sleep 2; done
for p in $(ps aux | grep '[p]seudo.py /content/teacher' | awk '{print $2}'); do kill $p; done
[ -s /content/m2/ema.pt ] || exit 1
cp /content/m2/ema.pt /content/teacher2.pt; mkdir -p /content/s2
nohup python src/train.py --hf models/PP-OCRv6_small_rec_st --init /content/s1_final.pt --teacher /content/teacher2.pt --out /content/s2 --minutes $1 --px 5200000 --lr 1.1e-3 --bb_lr .7 --warm 500 --steps 100000000 --workers 10 --eval_every 2500 --mix print_hi=1.8,font_hi=.8,print_en=1.3,font_en=.9,invoice=1,mixed=.5,random=.3,hand_hi=2.5,hand_en=5,cam_en=1.8,bentham=1.6,receipt=1.2,notes_en=2,notes_u=2.5,real_print=1.3,real_print_hi=.6,scene_hi=.05,skip=0,wild_hi=4,wild_u=3 > /content/s2/log.txt 2>&1 &
