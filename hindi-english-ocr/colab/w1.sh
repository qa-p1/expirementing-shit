# w1.sh MINUTES : after Fast (s5), a second big reader on lines stretched 1.5 times, from the finished Mini Pini. no teacher: its mistakes should differ
cd /content/ocr; while ! grep -aqs 'img/s' /content/s5/log.txt; do sleep 5; done; while [ $(ps aux | grep -c '[o]ut /content/s5 ') -gt 0 ] || [ $(ps aux | grep -c '[o]ut /content/v4 ') -gt 0 ]; do sleep 2; done
mkdir -p /content/w1; [ -f /content/start_w.pt ] || exit 1
WIDE=1.5 nohup python src/train.py --hf models/PP-OCRv6_medium_rec_st --init /content/start_w.pt --out /content/w1 --minutes $1 --px ${PXW:-13000000} --lr 4e-4 --warm 300 --steps 100000000 --workers 11 --eval_every 4000 $(grep -o '\-\-mix [^ ]*' /content/v3r.sh) > /content/w1/log.txt 2>&1 &
