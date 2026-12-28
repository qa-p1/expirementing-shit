for p in $(ps aux | grep -E '[s]tudent3.sh|[s]tage4.sh' | awk '{print $2}'); do kill $p; done; sleep 1
nohup setsid bash /content/ocr/colab/stage4.sh 62 > /content/st5.log 2>&1 &
sleep 1; ps aux | grep -c '[s]tage4.sh'; ps aux | grep -c '[s]tudent3.sh'
