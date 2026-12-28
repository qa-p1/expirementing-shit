# push.sh SESSION TAG files... : tar stream split in 60MB pieces, uploaded 4 at a time, verified, untarred into /content/ocr
S=$1; G=$2; shift 2; T=/tmp/claude-0/s/202613888399/scratchpad/push_$S$G; rm -rf $T; mkdir -p $T; tar cf - -C "$1" data | split -b 60000000 - $T/$G. ; bash colab/cb.sh $S "mkdir -p /content/ocr /content/in" 60 >/dev/null
f(){ n=$(basename $1); for i in 1 2 3 4 5 6 7 8; do timeout 100 colab --auth adc upload -s $S $1 /content/in/$n 2>&1 | grep -q Uploaded && { rm $1; echo ok; return; }; sleep 4; done; echo FAIL $n; }; export -f f; export S
sz=$(du -cb $T/* | tail -n 1 | cut -f1); ls $T/* | xargs -P 6 -I{} bash -c 'f {}' | sort | uniq -c
bash colab/cb.sh $S "cd /content/in; s=\$(cat $G.* | wc -c); echo sent $sz got \$s; [ \$s = $sz ] && cat $G.* | tar xf - -C /content/ocr && rm $G.* && du -sh /content/ocr/data/shards" 280
