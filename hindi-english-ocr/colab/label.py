"""Transcribe unlabelled real Hindi handwriting with a teacher model. usage: label.py model n_images out_prefix minutes"""
import sys,os,io,json,time,re,tarfile,random,threading,queue,base64
sys.path[:0]=['/content/ocr/src','/content/ocr/colab']
import numpy as np,cv2
from PIL import Image,ImageOps
def main():
    from vllm import LLM,SamplingParams; import torch; from shard import Writer
    sys.argv,args=['teach.py','x','x','x'],sys.argv; m,N,out,mins=args[1],int(args[2]),args[3],float(args[4])
    from teach import img,clean,PR as P0; from real import nt
    CH=set(open('/content/ocr/data/charset.txt',encoding='utf8').read().rstrip('\n')); PR='OCR:' if 'indic-ocr-0.9b' in m else P0
    bf=torch.cuda.is_bf16_supported(including_emulation=False); llm=LLM(m,dtype='bfloat16' if bf else 'float16',max_model_len=1536,gpu_memory_utilization=float(os.environ.get('GMU','.88')),limit_mm_per_prompt={'image':1},trust_remote_code=True,max_num_seqs=256,enable_prefix_caching=False,enforce_eager=True); sp=SamplingParams(temperature=0,max_tokens=64,logprobs=1)
    q=queue.Queue(6); T0=time.time(); skip=int(os.environ.get('SKIP','0'))
    def feed():
        k=0; r=random.Random(5)
        for i in range(skip,17):
            f=f'/content/wild_{i:02}.tar'
            if not os.path.exists(f): os.system(f'curl -sSL --retry 5 --retry-delay 5 -o {f} https://huggingface.co/datasets/evanilalitha/IIIT-INDIC-HW-WILD/resolve/main/images/hindi/hindi_{i:02}.tar')
            B=[]
            for x in (t:=tarfile.open(f)):
                if not x.isfile() or r.random()>float(os.environ.get('KEEP','.5')): continue
                b=t.extractfile(x).read(); g=cv2.imdecode(np.frombuffer(b,np.uint8),0)
                if g is None or min(g.shape)<14 or g.shape[1]>14*g.shape[0]: continue
                z=io.BytesIO(); img(b).save(z,'JPEG',quality=90); B.append((x.name,g,'data:image/jpeg;base64,'+base64.b64encode(z.getvalue()).decode())); k+=1
                if len(B)==1024: q.put(B); B=[]
                if k>=N: q.put(B); q.put(None); return
            os.remove(f)
        q.put(None)
    threading.Thread(target=feed,daemon=True).start(); W=Writer(out); meta=[]; n=0; S=0
    while (B:=q.get()) is not None:
        M=[[{'role':'user','content':[{'type':'image_url','image_url':{'url':u}},{'type':'text','text':PR}]}] for _,_,u in B]; o=llm.chat(M,sp,use_tqdm=False)
        for (name,g,_),x in zip(B,o):
            t=nt(clean(x.outputs[0].text)); c=(x.outputs[0].cumulative_logprob or 0)/max(1,len(x.outputs[0].token_ids)); n+=1
            if t and len(t)<80 and set(t)<=CH and x.outputs[0].finish_reason=='stop' and c>-1.: W.add(g,t,'wild_hi',88); meta.append((name,round(c,4)))
        print(n,len(meta),round(n/(time.time()-T0),1),'img/s',flush=True)
        if n//20480!=S: S=n//20480; json.dump(meta,open(out+'.meta','w')); off=len(W.t); W.close()
        if (time.time()-T0)/60>mins: break
    json.dump(meta,open(out+'.meta','w')); print('LABELLED',W.close(),flush=True); os._exit(0)
if __name__=='__main__': main()
