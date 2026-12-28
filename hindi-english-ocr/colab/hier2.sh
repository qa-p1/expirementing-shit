cd /content/ocr; ls -la /content/ht/train.tgz
for s in validation train; do nohup nice -n 10 python src/hier.py /content/ht $s > /content/ht/$s.log 2>&1 & done
