"""CTC recogniser trainer (PP-OCRv6 small backbone, new Hindi+English head, 4px time step)."""
import sys,os,time,math,glob,random,argparse,json,copy; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
import torch,torch.nn as nn,torch.nn.functional as F
from shard import *
P=argparse.ArgumentParser(); A=P.add_argument
A('--root',default='.'); A('--init'); A('--hf',default='models/PP-OCRv6_small_rec_st'); A('--out',default='run'); A('--steps',type=int,default=1000); A('--minutes',type=float,default=1e9); A('--px',type=int,default=48*320*256); A('--lr',type=float,default=1e-3); A('--workers',type=int,default=4); A('--mix',default=''); A('--eval_every',type=int,default=1000); A('--warm',type=int,default=300); A('--wd',type=float,default=.02); A('--teacher',default=''); A('--resume',action='store_true'); A('--bb_lr',type=float,default=.5); A('--t_hf',default='models/PP-OCRv6_medium_rec_st'); A('--kd',type=float,default=1.)
def charset(root='.'): return open(f'{root}/data/charset.txt',encoding='utf8').read().rstrip('\n')
class Net(nn.Module):
    def __init__(s,hf,n):
        super().__init__(); from transformers import AutoConfig,AutoModelForTextRecognition as M
        m=M.from_pretrained(hf) if os.path.exists(hf+'/model.safetensors') else M.from_config(AutoConfig.from_pretrained(hf)); s.bb=m.model.backbone; s.enc=m.head.encoder; s.fc=nn.Linear(m.config.hidden_size,n); s.drop=nn.Dropout(.1)
        nn.init.normal_(s.fc.weight,std=.02); nn.init.zeros_(s.fc.bias)
    def forward(s,x):
        if x.shape[1]==1: x=x.expand(-1,3,-1,-1)
        f=s.bb(x).feature_maps[-1]; f=F.avg_pool2d(f,(3,1)); return s.fc(s.drop(s.enc(f).last_hidden_state))
class Data(torch.utils.data.IterableDataset):
    """endless batches of similar-width images with a constant pixel budget"""
    def __init__(s,files,mix,px,seed): s.f,s.mix,s.px,s.seed=files,mix,px,seed
    def __iter__(s):
        wi=torch.utils.data.get_worker_info(); r=random.Random(s.seed*1000+(wi.id if wi else 0)); np.random.seed(r.randrange(2**31)); cv2.setNumThreads(1)
        while True:
            fs=sorted(f[:-4] for f in glob.glob(s.f+'/data/shards/*.npz') if time.time()-os.path.getmtime(f)>0 and os.path.exists(f[:-4]+'.json') and os.path.exists(f[:-4]+'.bin')) if isinstance(s.f,str) else s.f
            yield from s.run(fs,r)
    def run(s,fs,r):
        n=0; T=time.time(); R=[]
        for f in fs:
            try: q=Reader(f); assert len(q.t)==len(q.k); q.img(len(q.t)-1); R.append(q)
            except Exception as e: print('skip shard',f.split('/')[-1],type(e).__name__,flush=True)
        by={}
        for j,q in enumerate(R):
            k=np.array(q.k); 
            for kk in set(q.k): by.setdefault(kk,[]).append((j,np.where(k==kk)[0]))
        ks=[k for k in by if s.mix.get(k,1)>0]; wt=[s.mix.get(k,1.) for k in ks]; fl={k:([j for j,_ in by[k]],[len(i) for _,i in by[k]],{j:i for j,i in by[k]}) for k in ks}; buf={}
        while not (isinstance(s.f,str) and time.time()-T>240):
            k=r.choices(ks,wt)[0]; J,N,I=fl[k]; j=r.choices(J,N)[0]; i=int(I[j][r.randrange(len(I[j]))]); im=R[j].img(i); t=R[j].t[i]; im,t=join(r,R[j],i,im,t) if k=='wild_hi' and r.random()<.35 else (im,t); im=aug(r,im); w=im.shape[1]
            if w//4<len(t)+sum(a==b for a,b in zip(t,t[1:]))+1: im=cv2.resize(im,(int((len(t)*1.25+4)*4),48)); w=im.shape[1]
            if w>1600: continue
            b=(w+63)//64*64 if w<=512 else (w+127)//128*128; L=buf.setdefault(b,[]); L.append((im,t))
            if len(L)>=max(8,s.px//(48*b)):
                x=np.full((len(L),48,b),127,np.uint8)
                for n,(m,_) in enumerate(L): x[n,:,:m.shape[1]]=m
                yield torch.from_numpy(x),[t for _,t in L]; buf[b]=[]
def join(r,R,i,im,t):
    """several real words side by side -> one line (writers differ: the source is shuffled)"""
    I=[im]; T=[t]; m=r.randint(2,6); top=max(q[:,:].max() for q in (im,))
    for j in range(i+1,min(i+12,len(R.t))):
        if len(I)>=m or sum(x.shape[1] for x in I)>1100: break
        q=R.img(j); 
        if abs(float(np.median(q))-float(np.median(im)))>30 or R.k[j]!='wild_hi': continue
        if r.random()<.6:
            c=r.uniform(.78,1.); h=int(48*c); w=max(8,int(q.shape[1]*c)); z=np.full((48,w),int(np.percentile(q,75)),np.uint8); y=r.randint(0,48-h); z[y:y+h]=cv2.resize(q,(w,h),interpolation=cv2.INTER_AREA); q=z
        I.append(q); T.append(R.t[j])
    o=[]
    for n,q in enumerate(I):
        if n: a,b=I[n-1][:,-3:].astype(np.float32),q[:,:3].astype(np.float32); g=r.randint(5,22); f=np.linspace(0,1,g)[None]; o.append(np.clip(np.percentile(a,70)*(1-f)+np.percentile(b,70)*f+np.random.normal(0,2,(48,g)),0,255).astype(np.uint8))
        o.append(q)
    return np.concatenate(o,1),' '.join(T)
def aug(r,im):
    h,w=im.shape
    if r.random()<.5: im=cv2.resize(im,(max(8,int(w*r.uniform(.75,1.3))),h),interpolation=cv2.INTER_LINEAR); w=im.shape[1]
    if r.random()<.5:
        a,b=r.randint(-3,5),r.randint(-3,5); y0,y1=max(0,a),h-max(0,b); im=im[y0:y1]; im=cv2.copyMakeBorder(im,max(0,-a),max(0,-b),r.randint(0,6),r.randint(0,6),cv2.BORDER_REPLICATE); im=cv2.resize(im,(max(8,int(im.shape[1]*48/im.shape[0])),48),interpolation=cv2.INTER_LINEAR)
    if r.random()<.4: im=np.clip(255*(im/255.)**r.uniform(.6,1.7)*r.uniform(.8,1.1),0,255).astype(np.uint8)
    if r.random()<.2: im=cv2.GaussianBlur(im,(0,0),r.uniform(.3,1.1))
    if r.random()<.2: im=np.clip(im+np.random.normal(0,r.uniform(2,12),im.shape),0,255).astype(np.uint8)
    if r.random()<.1:
        w=im.shape[1]; q=r.randint(3,max(4,min(18,w//6))); x=r.randint(0,max(0,w-q)); im=im.copy(); im[:,x:x+q]=(im[:,x:x+q]*.4+im.mean()*.6).astype(np.uint8)
    return im
def decode(ids,cs):
    o=[]; p=0
    for a in ids:
        if a and a!=p: o.append(cs[a-1])
        p=a
    return ''.join(o)
def evaluate(net,root,cs,dev,sets,cap=1000):
    from common import score; import pyarrow.parquet as pq; net.eval(); R={}
    for n in sets:
        t=pq.read_table(f'{root}/data/test/{n}.parquet').to_pydict(); I=[]; 
        for b in t['png'][:cap]: I.append(fit(cv2.imdecode(np.frombuffer(b,np.uint8),0)))
        o=sorted(range(len(I)),key=lambda i:I[i].shape[1]); out=['']*len(I)
        gr=[]
        for i in o:
            if gr and len(gr[-1])<64 and I[gr[-1][0]].shape[1]//16==I[i].shape[1]//16: gr[-1].append(i)
            else: gr.append([i])
        for q in gr:
            W=(max(I[i].shape[1] for i in q)+15)//8*8; x=np.full((len(q),48,W),127,np.uint8)
            for k,i in enumerate(q): x[k,:,:I[i].shape[1]]=I[i]
            with torch.no_grad(): p=net(((torch.from_numpy(x).to(dev).float()/255-.5)/.5)[:,None]).argmax(-1).cpu().numpy()
            for k,i in enumerate(q): out[i]=decode(p[k][:I[i].shape[1]//4+1],cs)
        R[n]=score(out,t['text'][:cap]); R[n]['exact']=float(R[n]['exact'])
    net.train(); return R
def main():
    a=P.parse_args(); os.makedirs(a.out,exist_ok=True); dev='cuda' if torch.cuda.is_available() else 'cpu'; cs=charset(a.root); C={c:i+1 for i,c in enumerate(cs)}; torch.backends.cudnn.benchmark=False
    net=Net(a.hf,len(cs)+1).to(dev,memory_format=torch.channels_last); st0=0
    if a.init: print('init',net.load_state_dict(torch.load(a.init,map_location=dev)['ema']))
    tea=None
    if a.teacher: tea=Net(a.t_hf,len(cs)+1); tea.load_state_dict(torch.load(a.teacher,map_location='cpu')['ema']); tea=tea.to(dev,memory_format=torch.channels_last).eval().requires_grad_(False)
    ema=copy.deepcopy(net).eval(); bb=list(net.bb.parameters()); rest=list(net.enc.parameters())+list(net.fc.parameters()); opt=torch.optim.AdamW([dict(params=bb,lr=a.lr*a.bb_lr,m=a.bb_lr),dict(params=rest,lr=a.lr,m=1.)],weight_decay=a.wd,betas=(.9,.99),fused=dev=='cuda')
    bf=dev=='cuda' and torch.cuda.is_bf16_supported(including_emulation=False); sc=torch.amp.GradScaler(enabled=dev=='cuda' and not bf); ck=a.out+'/last.pt'
    if a.resume and os.path.exists(ck): z=torch.load(ck,map_location=dev); net.load_state_dict(z['net']); ema.load_state_dict(z['ema']); opt.load_state_dict(z['opt']); st0=z['step']; print('resumed',st0)
    mix={k:float(v) for k,v in (x.split('=') for x in a.mix.split(',') if x)}; files=sorted(f[:-4] for f in glob.glob(a.root+'/data/shards/*.npz')); print(len(files),'shards',mix,flush=True)
    dl=torch.utils.data.DataLoader(Data(a.root,mix,a.px,st0+1),batch_size=None,num_workers=a.workers,pin_memory=dev=='cuda',prefetch_factor=6 if a.workers else None); sets=[f.split('/')[-1][:-8] for f in glob.glob(a.root+'/data/test/*.parquet') if 'block' not in f]; T0=t0=time.time(); tl=n=tk=0
    def save(s): torch.save(dict(net=net.state_dict(),ema=ema.state_dict(),opt=opt.state_dict(),step=s,cs=cs),ck+'.tmp'); os.replace(ck+'.tmp',ck); torch.save(dict(ema={k:(v.half() if v.is_floating_point() else v).cpu() for k,v in ema.state_dict().items()},step=s,cs=cs),a.out+'/ema.pt')
    net.train(); s=st0
    for x,t in dl:
        fr=max((s)/a.steps,min(1,(time.time()-T0)/60/a.minutes)); f=min(1,(s+1)/a.warm)*(.02+.98*.5*(1+math.cos(math.pi*min(1,fr))))
        for g in opt.param_groups: g['lr']=a.lr*g['m']*f
        x=((x.to(dev,non_blocking=True).float()/255-.5)/.5)[:,None]; y=torch.tensor([C[c] for q in t for c in q],device=dev,dtype=torch.long); yl=torch.tensor([len(q) for q in t],device=dev)
        with torch.autocast(dev,dtype=torch.bfloat16 if (bf or dev=='cpu') else torch.float16,enabled=dev=='cuda'): z=net(x)
        lp=z.float().log_softmax(-1).transpose(0,1); kl=0.
        if tea is not None:
            with torch.no_grad(),torch.autocast(dev,dtype=torch.bfloat16 if (bf or dev=='cpu') else torch.float16,enabled=dev=='cuda'): zt=tea(x)
            lt=zt.float().log_softmax(-1).transpose(0,1); k=(lt.exp()*(lt-lp)).sum(-1).sum(0); nb=(lt.argmax(-1)>0).sum(0).clamp(min=1); kl=(k/nb**.5).mean()/3; tk+=float(kl.detach()) if (s+1)%10==0 else 0
        L=F.ctc_loss(lp,y,torch.full((len(t),),lp.shape[0],device=dev),yl,reduction='none',zero_infinity=True); L=((L*(yl>0))/yl.clamp(min=1)**.5).mean()/3; L=L+a.kd*kl
        opt.zero_grad(set_to_none=True); sc.scale(L).backward(); sc.unscale_(opt); torch.nn.utils.clip_grad_norm_(net.parameters(),5.); sc.step(opt); sc.update(); s+=1; tl+=float(L.detach()) if s%10==0 else 0; n+=len(t)
        d=min(.9995,(1+s)/(20+s))
        with torch.no_grad():
            E,Q=list(ema.state_dict().values()),list(net.state_dict().values()); fe=[e for e in E if e.is_floating_point()]; fq=[q for e,q in zip(E,Q) if e.is_floating_point()]; torch._foreach_mul_(fe,d); torch._foreach_add_(fe,fq,alpha=1-d)
        if s%100==0: print(f'{s} loss {tl/10:.3f} kd {tk/10:.3f} {n/(time.time()-t0):.0f} img/s {(time.time()-T0)/60:.1f}min lr {f*a.lr:.1e}',flush=True); tl=n=tk=0; t0=time.time()
        end=s>=a.steps or (time.time()-T0)/60>=a.minutes
        if s%a.eval_every==0 or end:
            R=evaluate(ema,a.root,cs,dev,sets); print('EVAL',s,json.dumps({k:[v['CER'],v['exact']] for k,v in R.items()}),flush=True); save(s); t0=time.time(); n=0
        if end: break
if __name__=='__main__': main()
