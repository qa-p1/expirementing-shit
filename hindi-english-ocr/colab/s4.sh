# s4.sh MINUTES : when the big model's run ends, train the small one (Fast) from its soft answers
cd /content/ocr; while [ $(ps aux | grep -c '[o]ut /content/v2c ') -gt 0 ]; do sleep 2; done
[ -s /content/v2c/ema.pt ] || exit 1
cp /content/v2c/ema.pt /content/teacher6.pt; mkdir -p /content/s4
nohup python src/train.py --hf models/PP-OCRv6_small_rec_st --init start_small.pt --teacher /content/teacher6.pt --t_hf models/PP-OCRv6_medium_rec_st --out /content/s4 --minutes $1 --px 5200000 --lr 7e-4 --bb_lr .7 --warm 400 --steps 100000000 --workers 11 --eval_every 2500 --mix print_hi=3,font_hi=.8,print_en=1.4,font_en=.8,invoice=1,mixed=.5,random=.3,hand_hi=4,hand_en=7,gnhk=2,ht_hand=3.2,ht_print=.5,bentham=1.4,receipt=1.2,notes_en=2.5,notes_u=0,real_print=1.2,real_print_hi=1.1,scene_hi=.05,skip=0,wild_hi=7,wild_u=0,short=.5,page_hi=4,page_en=3.5,page_messy=2.5,word_in=1.5,number=1.5,bill=6,note_hi=1,mybill=1.5 > /content/s4/log.txt 2>&1 &
