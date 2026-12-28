# teach_loop.sh : on the GPU machine: keep the teacher running and let it read every ask_NN.parquet that arrives; stops when a file named /content/t/enough exists and nothing is left
cd /content/t; pkill llama-server; nohup v/bin/vllm serve /content/t/q9 --served-model-name q9 --port 8001 --max-model-len 2048 --gpu-memory-utilization .94 --limit-mm-per-prompt '{"image":1}' --max-num-seqs 96 --quantization fp8 --no-enable-prefix-caching > vllm.log 2>&1 &
for k in $(seq 200); do curl -s localhost:8001/v1/models | grep -q '"id"' && break; sleep 2; done; echo "$(date +%T) teacher up"
python teach.py pilot.parquet out_q9f.json q9 http://localhost:8001 100 | cut -c1-900
while :; do n=0; for f in ask_*.parquet; do o=ans_${f#ask_}; o=${o%.parquet}.json; [ -f $o ] && continue; python -c "import pyarrow.parquet as p;p.read_table('$f',columns=['page'])" 2>/dev/null || continue; echo "$(date +%T) $f $(python teach.py $f tmp.json q9 http://localhost:8001 100 | head -1)"; mv tmp.json $o; n=1; done
 [ $n = 0 ] && { [ -f enough ] && break; sleep 5; }; done; pkill -f 'vllm serve'; echo "$(date +%T) LOOP_END"
