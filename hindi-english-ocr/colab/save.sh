# save.sh "message": copy code, results and docs into the git repo and push. Only adds or updates files, never deletes. No datasets, no account data.
O=/home/user/ocr; R=/home/user/expirementing-shit; D=$R/hindi-english-ocr
mkdir -p $D/src $D/colab $D/claude_test $D/results
cp $O/src/*.py $D/src/; cp $O/colab/*.sh $O/colab/*.py $D/colab/; cp $O/data/charset.txt $D/charset.txt; cp $O/claude_test/score.py $O/claude_test/ids.json $D/claude_test/
for r in $O/runs/*/; do n=$(basename $r); [ -f $r/log.txt ] && cp $r/log.txt $D/results/train_$n.log; done
if grep -rqiE --exclude=save.sh "@gmail|hf_[A-Za-z0-9]{20,}|ya29\.|gh[op]_[A-Za-z0-9]{20,}" $D; then echo "PRIVATE DATA FOUND, not pushing"; exit 1; fi
if [ -f $O/private/tools/leak.py ]; then $O/.venv/bin/python $O/private/tools/leak.py || { echo "PRIVATE BILL TEXT FOUND, not pushing"; exit 1; }; fi
cd $R && git add -- hindi-english-ocr README.md && git status --short | head -n 70
git commit -q -m "$1" -m "Co-Authored-By: Claude Opus 5.6 <noreply@anthropic.com>
Claude-Session: https://claude.ai/code/session_015owd4xfxBGzdDJshSdP5Jw" || exit 0
git push -u origin claude/hindi-english-ocr 2>&1 | tail -n 3
