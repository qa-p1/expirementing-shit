# final.sh BIG_EMA FAST_EMA(or -) TAG : split, export, shrink and test everything. writes exp/TAG_{fast,best,max}.onnx and out/fin_TAG_*.txt
cd /home/user/ocr; B=$1; F=$2; T=$3; P=.venv/bin/python; C=exp/v2c.chars.txt
if [ ! -f exp/${T}_max.onnx ]; then
$P src/split3.py $B runs/v4/$T 2>/dev/null | tail -1
(HF=PP-OCRv6_medium_rec_st $P src/export.py runs/v4/${T}_mini.pt exp/${T}_bestfull >/dev/null 2>&1) & (HF=PP-OCRv6_medium_rec_st $P src/export.py runs/v4/${T}_max.pt exp/${T}_maxfull >/dev/null 2>&1) & 
if [ "$F" != - ]; then (HF=PP-OCRv6_small_rec_st $P src/export.py $F exp/${T}_fastfull >/dev/null 2>&1) & else cp exp/s4.onnx exp/${T}_fastfull.onnx; fi; wait
$P src/shrink.py exp/${T}_fastfull.onnx exp/${T}_fast.onnx 8 32 8000; for k in best max; do $P src/shrink.py exp/${T}_${k}full.onnx exp/${T}_$k.onnx 8 32 40000; done
for k in fast best max fastfull bestfull maxfull; do cp $C exp/${T}_$k.chars.txt; done; ls -la exp/${T}_*.onnx | awk '{print $5,$9}'
fi
N=${N:-600}; for s in $(tr ',' ' ' < out/exams); do for k in fast best max; do Q=exp/${T}_fast.onnx; [ $k = fast ] && Q=; PARTNER=$Q $P src/pipe.py exp/${T}_$k.onnx $N $s >> out/fin_${T}_$k.txt; done; done
echo DONE $T
