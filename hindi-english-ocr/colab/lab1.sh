cd /content/ocr; while ! grep -q "EVAL 4000" /content/s1/log.txt; do sleep 5; done; cp /content/s1/last.pt /content/s1_4000.pt
CONF=.93 TARS='^0[0-5]' NP=5 python src/pseudo.py /content/s1_4000.pt /content/wild data/shards/wild_a > /content/lab1.log 2>&1
