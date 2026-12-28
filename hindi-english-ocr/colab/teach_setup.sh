# teach_setup.sh : on the GPU machine, while training still runs: get the teacher programs and weights
mkdir -p /content/t; cd /content/t; pip install -q uv
(nice -n 15 uv venv -q v && nice -n 15 uv pip install -q -p v/bin/python vllm && echo VLLM ok || echo VLLM fail) > setup_vllm.log 2>&1 &
(python - <<'P'
from huggingface_hub import snapshot_download as d
print(d('Qwen/Qwen3.5-9B',local_dir='/content/t/q9',allow_patterns=['*.json','*.safetensors','*.txt','*.jinja']))
P
) > setup_q9.log 2>&1 &
(git clone -q --depth 1 https://github.com/ggml-org/llama.cpp && cd llama.cpp && nice -n 15 cmake -B b -DGGML_CUDA=ON -DLLAMA_CURL=OFF -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=89 > cm.log 2>&1 && nice -n 15 cmake --build b -j 8 --target llama-server > mk.log 2>&1; ls -la b/bin/llama-server) > setup_lcpp.log 2>&1 &
sleep 1; echo started
