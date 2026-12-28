cd /content/ocr; while ! grep -q DONE /content/ht/train.log; do sleep 3; done
for n in hth_validation hth_train htp_validation htp_train; do python src/sift.py /content/m3b/ema.pt data/hold5/$n data/hold5/f_$n 2>&1 | grep kept & done; wait
for n in hth_validation hth_train htp_validation htp_train; do mv data/hold5/f_$n.bin data/shards/$n.bin; mv data/hold5/f_$n.npz data/shards/$n.npz; mv data/hold5/f_$n.json data/shards/$n.json; done
HF=models/PP-OCRv6_medium_rec_st python src/cuts.py /content/m3b/ema.pt hth_validation hth_train 2>&1 | grep cut; echo ADDED
