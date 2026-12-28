cd /content/ht; G=https://github.com/google-research-datasets/hiertext/raw/main/gt; B=https://open-images-dataset.s3.amazonaws.com/ocr
for s in validation train; do ( curl -sL -o $s.jsonl.gz $G/$s.jsonl.gz; curl -s -o $s.tgz $B/$s.tgz; cd /content/ocr; nice -n 10 python src/hier.py /content/ht $s > /content/ht/$s.log 2>&1; echo END >> /content/ht/$s.log ) & done; wait
