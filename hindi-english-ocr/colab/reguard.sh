for p in $(ps aux | grep '[v]mguard.py' | awk '{print $2}'); do kill $p; done; sleep 1
nohup setsid python3 /content/vmguard.py $1 > /content/vmg.out 2>&1 &
sleep 11; cat /content/vmguard.log; ps aux | grep -c '[v]mguard.py'
