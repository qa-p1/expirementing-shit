# continue round 3 with clean word cuts and nothing hidden near the edges
cd /content/ocr
for p in $(ps aux | grep '[s]tudent3.sh' | awk '{print $2}') $(ps aux | grep '[o]ut /content/m3 ' | awk '{print $2}'); do kill $p; done; sleep 4
cp /content/m3/ema.pt /content/m3_start.pt; mkdir -p /content/m3b
nohup python src/train.py --hf models/PP-OCRv6_medium_rec_st --init /content/m3_start.pt --out /content/m3b --minutes $1 --px 3932160 --lr 6e-4 --warm 300 --steps 100000000 --workers 11 --eval_every 2000 --mix print_hi=2,font_hi=.8,print_en=1.2,font_en=.9,invoice=1,mixed=.5,random=.3,hand_hi=3,hand_en=5,gnhk=1.2,cam_en=2.2,bentham=2,receipt=1.2,notes_en=3,notes_u=0,real_print=1.3,real_print_hi=1.3,scene_hi=.05,skip=0,wild_hi=5.5,wild_u=0 > /content/m3b/log.txt 2>&1 &
sleep 6; nohup setsid bash colab/student3.sh 80 > /content/st4.log 2>&1 &
sleep 2; ps aux | grep -E '[s]tudent3|[o]ut /content/m3b' | wc -l
