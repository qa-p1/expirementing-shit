# cb.sh SESSION "shell command" [timeout] -> run on the VM. Retries only when the link dropped during the set-up step, i.e. before the command itself ran.
C="colab --auth adc"; P=$(python3 -c 'import json,sys;print("import subprocess\nr=subprocess.run(%s,shell=True,capture_output=True,text=True)\nprint(r.stdout[-6000:],r.stderr[-1500:])"%json.dumps(sys.argv[1]))' "$2")
for i in 1 2 3 4; do o=$(echo "$P" | timeout ${3:-90} $C exec --timeout 900 -s $1 2>&1); if echo "$o" | grep -q "Connection was lost" && echo "$o" | grep -q "execution.py:293"; then sleep 2; continue; fi; break; done
if echo "$o" | grep -q "Traceback (most recent call last) ─"; then echo "LINK ERROR: $(echo "$o" | tail -n 1)"; exit 1; fi; echo "$o"
