# teach_pilot.sh : on the GPU machine: when training has ended, test two teachers on the same 580 exam pictures
cd /content/t; while pgrep -f '[o]ut /content/s4 ' >/dev/null; do sleep 3; done; sleep 2; date +%T
up(){ for k in $(seq 150); do curl -s localhost:$1/v1/models | grep -q '"id"' && return 0; sleep 3; done; return 1; }
while ! grep -qE 'VLLM' setup_vllm.log; do sleep 3; done; cat setup_vllm.log | tail -1
nohup v/bin/vllm serve /content/t/q9 --served-model-name q9 --port 8001 --max-model-len 2048 --gpu-memory-utilization .94 --limit-mm-per-prompt '{"image":1}' --max-num-seqs 64 > vllm.log 2>&1 & P=$!
if up 8001; then date +%T; python teach.py pilot.parquet out_q9.json q9 http://localhost:8001 64; else echo q9 did not start; grep -aE "Error|error" vllm.log | tail -4; fi; kill $P; pkill -f 'vllm serve'; sleep 8; date +%T
if [ -x llama.cpp/b/bin/llama-server ] && ls q27/*Q4_K_M.gguf >/dev/null; then nohup llama.cpp/b/bin/llama-server -m q27/Qwen3.8-27B-UD-Q4_K_M.gguf --mmproj q27/mmproj-F16.gguf -ngl 99 -c 16384 -np 16 --port 8002 --jinja > lcpp.log 2>&1 & P=$!
if up 8002; then date +%T; python teach.py pilot.parquet out_q27.json q27 http://localhost:8002 16; else echo q27 did not start; tail -4 lcpp.log; fi; kill $P; fi; date +%T; echo PILOT_END
