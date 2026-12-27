cd /content/ocr; cp /content/s1/last.pt /content/s1_6000.pt
CONF=.93 TARS='^(06|07|08|09|10)' NP=5 python src/pseudo.py /content/s1_6000.pt /content/wild data/shards/wild_b > /content/lab2.log 2>&1 &
CONF=.93 TARS='^1[1-6]' NP=5 python src/pseudo.py /content/s1_6000.pt /content/wild data/shards/wild_b > /content/lab3.log 2>&1 &
wait; echo BOTHDONE >> /content/lab2.log
