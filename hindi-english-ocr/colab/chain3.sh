# chain3.sh : on the GPU machine: the moment the teacher tests are over, start the long run (no idle GPU); new shards join by themselves
while ! grep -q Q35_END /content/t/q35.log; do sleep 2; done; sleep 3; cd /content/ocr && tar xf /content/code.tar; bash /content/v3.sh v3 /content/v2c.pt 510; date +%T; echo CHAINED
