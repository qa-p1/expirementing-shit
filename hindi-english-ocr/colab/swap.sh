for p in $(ps aux | grep '[s]tudent.sh' | awk '{print $2}'); do kill $p; done; nohup setsid bash /content/ocr/colab/stage2.sh 70 > /content/st2.log 2>&1 &
sleep 1; echo student $(ps aux | grep -c '[s]tudent.sh') stage2 $(ps aux | grep -c '[s]tage2.sh'); mkdir -p /content/ocr/exp
