for p in $(ps aux | grep '[s]tage2.sh' | awk '{print $2}'); do kill $p; done; sleep 1; nohup setsid bash /content/ocr/colab/stage2.sh 75 > /content/st2.log 2>&1 &
sleep 2; echo stage2 $(ps aux | grep -c '[s]tage2.sh')
