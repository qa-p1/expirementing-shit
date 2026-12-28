for p in $(ps aux | grep '[s]tudent3.sh' | awk '{print $2}'); do kill $p; done; sleep 1
nohup setsid bash /content/ocr/colab/student3.sh 80 > /content/st4.log 2>&1 &
sleep 1; ps aux | grep -c '[s]tudent3.sh'; ps aux | grep -c '[o]ut /content/m3b '
