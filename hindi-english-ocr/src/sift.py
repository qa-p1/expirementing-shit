"""drop lines whose label the model strongly disagrees with. usage: sift.py CKPT SRC DST"""
import sys,os;sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
import torch,numpy as np;from train import Net,charset,decode;from shard import Reader,Writer,pad,fit;from rapidfuzz.distance import Levenshtein as Lv
dev='cuda' if torch.cuda.is_available() else 'cpu';cs=charset();net=Net('models/PP-OCRv6_medium_rec_st',len(cs)+1);net.load_state_dict(torch.load(sys.argv[1],map_location='cpu')['ema']);net=net.to(dev).eval();R=Reader(sys.argv[2]);W=Writer(sys.argv[3]);n=len(R.t);I=sorted(range(n),key=lambda i:int(R.w[i]));B=[];keep={};bad=[]
for i in I:
    if B and len(B[-1])<128 and R.w[i]-R.w[B[-1][0]]<48: B[-1].append(i)
    else: B.append([i])
for b in B:
    M=[fit(pad(R.img(i))) for i in b];w=(max(m.shape[1] for m in M)+15)//8*8;x=np.full((len(b),48,w),127,np.uint8)
    for k,m in enumerate(M): x[k,:,:m.shape[1]]=m
    with torch.no_grad(),torch.autocast(dev,dtype=torch.bfloat16,enabled=dev=='cuda'): p=net(((torch.from_numpy(x).to(dev).float()/255-.5)/.5)[:,None]).argmax(-1).cpu().numpy()
    for k,i in enumerate(b): g=decode(p[k][:M[k].shape[1]//4+1],cs).strip();e=Lv.distance(g.lower(),R.t[i].lower())/max(1,len(R.t[i]));keep[i]=e<=(.5 if len(R.t[i])>3 else .67);bad.append((e,R.t[i],g))
for i in range(n):
    if keep[i]: W.add(R.img(i),R.t[i],R.k[i],92)
W.close();s=sorted(bad);print(sys.argv[2],n,'kept',sum(keep.values()),'letters wrong before learning',round(100*sum(Lv.distance(a.lower(),b.lower()) for _,a,b in bad)/sum(len(a) for _,a,_ in bad),1),'dropped e.g.',[x[1:] for x in bad if x[0]>.6][::97][:8],flush=True)
