# wait.sh 'regex' FILE_ON_VM MAXSEC : poll the VM until the pattern shows up
e=$((SECONDS+$3)); while [ $SECONDS -lt $e ]; do o=$(bash colab/cb.sh big "echo HITS=\$(grep -cE '$1' $2 2>/dev/null)" 25 2>/dev/null | grep -oP 'HITS=\K[0-9]+'); [ -n "$o" ] && [ "$o" -gt 0 ] && break; sleep 25; done
bash colab/cb.sh big "tail -n 4 $2 | cut -c1-300; grep EVAL /content/s1/log.txt | tail -n 2; tail -n 1 /content/s1/log.txt; cat /content/vmguard.log" 30; tail -n 1 logs/guard.log; colab --auth adc usage | head -1; date +%T
