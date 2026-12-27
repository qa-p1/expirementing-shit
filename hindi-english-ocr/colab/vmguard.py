# runs ON the GPU machine: unassign it after 14 min of idle GPU, or at the deadline (unix time in argv[1])
import subprocess,time,sys,os,urllib.request
dl=float(sys.argv[1]); last=time.time()
while True:
    try: u=max(int(subprocess.run('nvidia-smi --query-gpu=utilization.gpu --format=csv,noheader,nounits',shell=True,capture_output=True,text=True).stdout.split()[0]) for _ in range(8) if not time.sleep(1))
    except Exception: u=0
    if u>=3: last=time.time()
    open('/content/vmguard.log','w').write(f'{time.ctime()} util {u} idle {time.time()-last:.0f}s left {(dl-time.time())/60:.0f}min\n')
    if time.time()-last>840 or time.time()>dl: print(urllib.request.urlopen(urllib.request.Request(f"http://{os.environ['TBE_RUNTIME_ADDR']}/unassign",data=b'',method='POST')).status,flush=True); time.sleep(60)
    time.sleep(12)
