"""where the words of each training line start and end, found with the model itself. usage: cuts.py CKPT NAME..  -> NAME.cut.json"""
import sys,os,json;sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
import torch,numpy as np
from concurrent.futures import ThreadPoolExecutor
from train import Net,charset; from shard import Reader; from rapidfuzz.distance import Levenshtein as Lv
dev='cuda' if torch.cuda.is_available() else 'cpu'; cs=charset(); net=Net(os.environ.get('HF','models/PP-OCRv6_medium_rec_st'),len(cs)+1); net.load_state_dict(torch.load(sys.argv[1],map_location='cpu')['ema']); net=net.to(dev).eval(); LIM=int(os.environ.get('LIM','99999999'))
def cut(p,t,w):
    ch=[];pos=[];q=0
    for i,a in enumerate(p):
        if a and a!=q: ch.append(cs[a-1]);pos.append(i)
        q=a
    g=''.join(ch)
    if ' ' not in t or len(g.split())!=len(t.split(' ')) or '  ' in t or Lv.distance(g.strip(),t)>.15*len(t): return None
    o=[]
    for i,c in enumerate(ch):
        if c==' ' and 0<i<len(ch)-1 and ch[i-1]!=' ': o.append(int(4*(pos[i-1]+pos[i+1])/2+2))
    return o if len(o)==len(t.split(' '))-1 and all(4<=x<=w-4 for x in o) else None
for n in sys.argv[2:]:
    try: R=Reader('data/shards/'+n)
    except Exception as e: print(n,'skipped',type(e).__name__); continue
    N=min(LIM,len(R.t)); O=[None]*len(R.t); idx=sorted((i for i in range(N) if ' ' in R.t[i]),key=lambda i:int(R.w[i])); B=[]
    for i in idx:
        if B and len(B[-1])<128 and R.w[i]-R.w[B[-1][0]]<48: B[-1].append(i)
        else: B.append([i])
    def load(b):
        W=(int(max(R.w[i] for i in b))+15)//8*8; x=np.full((len(b),48,W),127,np.uint8)
        for k,i in enumerate(b): m=R.img(i); x[k,:,:m.shape[1]]=m
        return b,x
    with ThreadPoolExecutor(3) as ex, torch.no_grad():
        for b,x in ex.map(load,B):
            with torch.autocast(dev,dtype=torch.bfloat16,enabled=dev=='cuda'): p=net(((torch.from_numpy(x).to(dev).float()/255-.5)/.5)[:,None]).argmax(-1).cpu().numpy()
            for k,i in enumerate(b): O[i]=cut(p[k][:int(R.w[i])//4+1],R.t[i],int(R.w[i]))
    json.dump(O,open('data/shards/'+n+'.cut.tmp','w')); os.replace('data/shards/'+n+'.cut.tmp','data/shards/'+n+'.cut.json'); print(n,'lines with words',len(idx),'cut',sum(o is not None for o in O),flush=True)
