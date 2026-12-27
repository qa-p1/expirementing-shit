cd /content/ocr; python - <<'P'
import json; p='data/shards/gnhk.json'; j=json.load(open(p)); j['k']=['cam_en' if k=='hand_en' else k for k in j['k']]; json.dump(j,open(p,'w'),ensure_ascii=False)
P
nohup bash colab/dl.sh > /content/dl.log 2>&1 &
mkdir -p /content/m1; nohup python src/train.py --hf models/PP-OCRv6_medium_rec_st --out /content/m1 --minutes 80 --px 3932160 --lr 8e-4 --warm 500 --steps 100000000 --workers 9 --eval_every 2000 --mix print_hi=2,font_hi=.8,print_en=1.3,font_en=.8,invoice=.9,mixed=.5,random=.25,hand_hi=3,hand_en=3.2,cam_en=1,notes_en=2,real_print=1.4,real_print_hi=.6,scene_hi=.05,skip=0,wild_hi=6.5 > /content/m1/log.txt 2>&1 &
