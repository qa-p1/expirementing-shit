# switch4.sh : stop run v3 (its extra depth had collapsed), go on from its weights with the repaired Max
for p in $(pgrep -f 'out /content/v3 '); do kill $p; done; for p in $(pgrep -f '^bash /content/s5[.]sh'); do kill $p; done; for p in $(pgrep -f 'out /content/tst/r'); do kill $p; done; sleep 5; cp /content/train_new.py /content/ocr/src/train.py; cp /content/v3/ema.pt /content/v3keep.pt
DEEP=6x336 bash /content/v3.sh v4 /content/v3keep.pt 440; setsid nohup bash /content/s5b.sh 210 > /content/s5chain.log 2>&1 & sleep 1; date +%T; echo SWITCHED
