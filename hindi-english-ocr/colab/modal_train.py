"""Mini Pini training on Modal. One GPU function with a hard time limit; it ends by itself, so nothing keeps running or costing.
data:   modal volume put minipini LOCAL /ocr/...        run: modal run --detach colab/modal_train.py --name m5 --minutes 150 --args "..."
"""
import modal,os
GPU=os.environ.get('MP_GPU','A100-40GB');app=modal.App('minipini');vol=modal.Volume.from_name('minipini',create_if_missing=True)
image=modal.Image.debian_slim(python_version='3.12').pip_install('torch','transformers','numpy','opencv-python-headless','pyarrow','rapidfuzz','safetensors','pyyaml')
@app.function(image=image,gpu=GPU,cpu=12,memory=40960,volumes={'/v':vol},timeout=5*3600,ephemeral_disk=524288,max_containers=2)
def train(name,minutes,args):
    import subprocess,time,shutil,threading
    t0=time.time();print(subprocess.run('nvidia-smi --query-gpu=name,memory.total --format=csv,noheader; nproc',shell=True,capture_output=True,text=True).stdout)
    subprocess.run('mkdir -p /root/ocr && cp -r /v/ocr/. /root/ocr/',shell=True,check=True);print(f'copied in {time.time()-t0:.0f}s',flush=True);o=f'/v/out/{name}';w=f'/root/out/{name}';os.makedirs(o,exist_ok=True);os.makedirs(w,exist_ok=True)
    f=open(f'{w}/log.txt','a');p=subprocess.Popen(f'python src/train.py --out {w} --minutes {minutes} {args}',shell=True,cwd='/root/ocr',stdout=f,stderr=subprocess.STDOUT);last=0;seen=0
    while True:
        done=p.poll() is not None
        if time.time()-last>90 or done:
            for q in('log.txt','ema.pt'):
                if os.path.exists(f'{w}/{q}'):
                    shutil.copy(f'{w}/{q}',f'{o}/{q}.tmp');os.replace(f'{o}/{q}.tmp',f'{o}/{q}')
            vol.commit();last=time.time();L=open(f'{w}/log.txt').read().split('\n');print('\n'.join(x[:700] for x in L[seen:-1]),flush=True);seen=max(0,len(L)-1)
        if done:break
        if time.time()-t0>(minutes+25)*60:p.kill();print('time limit, stopped')
        time.sleep(5)
    return f'exit {p.returncode}, {(time.time()-t0)/60:.0f} minutes'
@app.local_entrypoint()
def main(name:str,minutes:float,args:str):print(train.remote(name,minutes,args))
