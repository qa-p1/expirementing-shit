# go5.sh SESSION END : make a fresh fast machine ready: guard first, then code, models, tests, all training sets. END = unix time of the hard stop
cd /home/user/ocr; M=$1; D=$2; S=/tmp/claude-0/s/202613888399/scratchpad; C="colab --auth adc"
timeout 60 $C upload -s $M colab/vmguard.py /content/vmguard.py | tail -1; timeout 60 $C upload -s $M colab/v3r.sh /content/v3r.sh | tail -1
bash colab/cb.sh $M "cd /content; sed -i 's/>840/>2400/' vmguard.py; (setsid nohup python3 vmguard.py $D > vmg.out 2>&1 &); mkdir -p /content/in /content/ocr; pip install -q timm rapidfuzz pyarrow 'transformers==5.24.1' 2>&1 | tail -1; nvidia-smi --query-gpu=name,memory.total --format=csv,noheader; nproc; free -g | sed -n 2p" 200
up(){ for i in 1 2 3 4 5 6; do timeout 120 colab --auth adc upload -s $M $1 /content/in/$(basename $1) 2>&1 | grep -q Uploaded && { rm $1; return; }; sleep 3; done; echo FAIL $1; }; export -f up; export M
send(){ g=$1; T=$S/go_$g; rm -rf $T; mkdir -p $T; tar cf - --transform 's#^\(data/hold[0-9]*\|private/shards\)/#data/shards/#' "${@:2}" | split -b 50000000 - $T/$g. ; z=$(du -cb $T/* | tail -1 | cut -f1); ls $T/* | xargs -P 8 -I{} bash -c 'up {}'
 bash colab/cb.sh $M "cd /content/in; s=\$(cat $g.* | wc -c); [ \$s = $z ] && cat $g.* | tar xf - -C /content/ocr && rm $g.* && echo OK $g" 200; rm -rf $T; echo "$(date +%T) $g"; }
export -f send; export S; send base src/*.py data/charset.txt data/test models/PP-OCRv6_medium_rec_st models/PP-OCRv6_small_rec_st
ls $S/mv | xargs -P 2 -I{} bash -c 'send {} $(cat $S/mv/{})'
bash colab/cb.sh $M "ls /content/ocr/data/shards/*.npz | wc -l; du -sh /content/ocr/data/shards" 40; echo ALLSENT
