# q35_test.sh : on the GPU machine: when the 9B teacher has read everything, test Qwen4 35B on the same exam pictures
cd /content/t; touch enough; while ! grep -q LOOP_END loop.log; do sleep 2; done; sleep 4; date +%T; M=$(find q35 -name '*00001-of*.gguf' | head -1)
for nc in 0 4 10; do nohup llama.cpp/b/bin/llama-server -m $M --mmproj $(find q35 -name 'mmproj*' | head -1) -ngl 99 --n-cpu-moe $nc -c 20480 -np 20 --cache-ram 0 --port 8002 --jinja > lcpp35.log 2>&1 & P=$!
 ok=0; for k in $(seq 70); do curl -s localhost:8002/v1/models | grep -q '"id"' && curl -s localhost:8002/health | grep -q ok && { ok=1; break; }; kill -0 $P 2>/dev/null || break; sleep 2; done; [ $ok = 1 ] && break; kill $P 2>/dev/null; sleep 3; done
echo "up=$ok cpu-moe=$nc $(date +%T)"; [ $ok = 1 ] && timeout 420 python teach.py pilot.parquet out_q35.json q35 http://localhost:8002 20 | cut -c1-1200; tail -2 lcpp35.log; pkill llama-server; date +%T; echo Q35_END
