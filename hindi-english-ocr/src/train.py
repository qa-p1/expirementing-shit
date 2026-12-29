"""CTC recogniser trainer (PP-OCRv6 small backbone, new Hindi+English head, 4px time step)."""
import sys,os,time,math,glob,random,argparse,json,copy; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
import torch,torch.nn as nn,torch.nn.functional as F
from shard import *
P=argparse.ArgumentParser(); A=P.add_argument
A('--root',default='.'); A('--init'); A('--hf',default='models/PP-OCRv6_small_rec_st'); A('--out',default='run'); A('--steps',type=int,default=1000); A('--minutes',type=float,default=1e9); A('--px',type=int,default=48*320*256); A('--lr',type=float,default=1e-3); A('--workers',type=int,default=4); A('--mix',default=''); A('--eval_every',type=int,default=1000); A('--warm',type=int,default=300); A('--wd',type=float,default=.02); A('--teacher',default=''); A('--resume',action='store_true'); A('--bb_lr',type=float,default=.5); A('--t_hf',default='models/PP-OCRv6_medium_rec_st'); A('--kd',type=float,default=1.); A('--deep',default=''); A('--self_kd',type=float,default=.3); A('--solo',type=int,default=2000); A('--deep_lr',type=float,default=1.5)
def charset(root='.'): return open(f'{root}/data/charset.txt',encoding='utf8').read().rstrip('\n')
class Block(nn.Module):
    """look at neighbours (depth-wise conv), then at the whole line (attention), then think (mlp)"""
    def __init__(s,d,h,drop=.1):
        super().__init__(); s.h=h; s.n0=nn.LayerNorm(d); s.c=nn.Conv1d(d,d,9,padding=4,groups=d); s.n1=nn.LayerNorm(d); s.q=nn.Linear(d,3*d); s.o=nn.Linear(d,d); s.n2=nn.LayerNorm(d); s.f1=nn.Linear(d,4*d); s.f2=nn.Linear(4*d,d); s.drop=nn.Dropout(drop)
    def forward(s,x):
        x=x+s.c(s.n0(x).transpose(1,2)).transpose(1,2); b,t,d=x.shape; q,k,v=s.q(s.n1(x)).view(b,t,3,s.h,d//s.h).permute(2,0,3,1,4).unbind(0)
        if torch.onnx.is_in_onnx_export(): z=((q@k.transpose(-1,-2))*((d//s.h)**-.5)).softmax(-1)@v
        else: z=F.scaled_dot_product_attention(q,k,v)
        x=x+s.drop(s.o(z.transpose(1,2).reshape(b,t,d))); return x+s.drop(s.f2(F.gelu(s.f1(s.n2(x)))))
class Deep(nn.Module):
    """extra depth for the biggest model: a second reader on the same eyes. It reads by itself; the final answer is the average of both readers"""
    def __init__(s,c,e,d,k,n):
        super().__init__(); s.bn=nn.BatchNorm1d(c+e); s.i=nn.Linear(c+e,d); s.b=nn.ModuleList(Block(d,d//48) for _ in range(k)); s.n=nn.LayerNorm(d); s.o=nn.Linear(d,n)
        for q in s.modules():
            if isinstance(q,nn.Linear): nn.init.normal_(q.weight,std=.02); nn.init.zeros_(q.bias)
        for q in s.b:
            for w in (q.o,q.f2): nn.init.normal_(w.weight,std=.02/(2*k)**.5)
            nn.init.normal_(q.c.weight,std=.02); nn.init.zeros_(q.c.bias)
        nn.init.normal_(s.i.weight,std=(1/(c+e))**.5)
    def forward(s,f,h):
        x=s.i(s.bn(torch.cat([f,h],1)).transpose(1,2))
        for b in s.b: x=b(x)
        return s.o(s.n(x))
def deepof(sd):
    """size of the extra part in a saved model, e.g. 6x384, or nothing"""
    return f"{1+max(int(k.split('.')[2]) for k in sd if k.startswith('deep.b.'))}x{sd['deep.i.weight'].shape[0]}" if 'deep.bn.weight' in sd else ''
class Net(nn.Module):
    def __init__(s,hf,n,deep=''):
        super().__init__(); from transformers import AutoConfig,AutoModelForTextRecognition as M
        m=M.from_pretrained(hf) if os.path.exists(hf+'/model.safetensors') else M.from_config(AutoConfig.from_pretrained(hf)); s.bb=m.model.backbone; s.enc=m.head.encoder; s.fc=nn.Linear(m.config.hidden_size,n); s.drop=nn.Dropout(.15)
        nn.init.normal_(s.fc.weight,std=.02); nn.init.zeros_(s.fc.bias); s.deep=None
        if deep: k,d=map(int,deep.split('x')); s.deep=Deep(m.config.backbone_config.block_configs[-1][-1][2],m.config.hidden_size,d,k,n)
    def forward(s,x):
        if x.shape[1]==1: x=x.expand(-1,3,-1,-1)
        f=s.bb(x).feature_maps[-1]; f=F.avg_pool2d(f,(3,1)); h=s.enc(f).last_hidden_state; o=s.fc(s.drop(h))
        if s.deep is None: return o
        z=s.deep(f.squeeze(2),h.transpose(1,2)); return (o,z) if s.training else (o.log_softmax(-1)+z.log_softmax(-1))/2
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
            try: q=Reader(f); q.path=f; assert len(q.t)==len(q.k); q.img(len(q.t)-1); R.append(q)
            except Exception as e: print('skip shard',f.split('/')[-1],type(e).__name__,flush=True)
        by={}; CUT.clear()
        for q in R:
            c=getattr(q,'path','')+'.cut.json'
            if os.path.exists(c): CUT[id(q)]=json.load(open(c))
        for j,q in enumerate(R):
            k=np.array(q.k); 
            for kk in set(q.k): by.setdefault(kk,[]).append((j,np.where(k==kk)[0]))
        ks=[k for k in by if s.mix.get(k,1)>0]; wt=[s.mix.get(k,1.) for k in ks]; fl={k:([j for j,_ in by[k]],[len(i) for _,i in by[k]],{j:i for j,i in by[k]}) for k in ks}; buf={}
        while not (isinstance(s.f,str) and time.time()-T>240):
            k=r.choices(ks,wt)[0]; J,N,I=fl[k]; j=r.choices(J,N)[0]; i=int(I[j][r.randrange(len(I[j]))]); im=R[j].img(i); t=R[j].t[i]; im,t=join(r,R[j],i,im,t) if (k in('wild_hi','wild_v','hand_hi','ht_hand','op_hindi') or k in('hand_en','word_in','word_ssl','word_hi','num_ssl') and ' ' not in t) and r.random()<({'wild_hi':.35,'wild_v':.35,'hand_hi':.35,'num_ssl':.15}.get(k,.5)) else recombine(r,R[j],i,im,t) if CUT.get(id(R[j])) and r.random()<.45 else (im,t); im=augh(r,im) if k in HANDS and im.shape[1]>=32 and r.random()<.75 else im; im=wide(aug(r,im)); w=im.shape[1]
            if w//4<len(t)+sum(a==b for a,b in zip(t,t[1:]))+1: im=cv2.resize(im,(int((len(t)*1.25+4)*4),48)); w=im.shape[1]
            if w>1600*WIDE: continue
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
        if abs(float(np.median(q))-float(np.median(im)))>30 or R.k[j]!=R.k[i]: continue
        if r.random()<.6:
            c=r.uniform(.78,1.); h=int(48*c); w=max(8,int(q.shape[1]*c)); z=np.full((48,w),int(np.percentile(q,75)),np.uint8); y=r.randint(0,48-h); z[y:y+h]=cv2.resize(q,(w,h),interpolation=cv2.INTER_AREA); q=z
        I.append(q); T.append(R.t[j])
    o=[]
    for n,q in enumerate(I):
        if n: a,b=I[n-1][:,-3:].astype(np.float32),q[:,:3].astype(np.float32); g=r.randint(5,22); f=np.linspace(0,1,g)[None]; o.append(np.clip(np.percentile(a,70)*(1-f)+np.percentile(b,70)*f+np.random.normal(0,2,(48,g)),0,255).astype(np.uint8))
        o.append(q)
    return np.concatenate(o,1),' '.join(T)
CUT={}; HANDS={'ht_hand','hand_en','gnhk','hand_hi','cam_en','bentham','notes_en','notes_u','wild_hi','wild_u','page_hi','page_en','page_messy','word_in','bill','number','mybill','note_hi','word_ssl','num_ssl','word_hi','real_hand','wild_v','date','tight','shop','caps','op_office','op_photo','op_hindi','op_line_hi','op_line_en'}
def clean(q,C):
    """the emptiest column near each word gap, or None where letters touch"""
    d=np.clip(int(np.percentile(q[::3,::5],70))-q[1:-1].astype(np.int16),0,None); d[d<18]=0; d=d.sum(0).astype(np.float32); lim=.06*float(np.partition(d,int(.9*len(d))-1)[int(.9*len(d))-1])+1; v=cv2.blur(d[None],(3,1))[0]; o=[]
    for c in C:
        a,b=max(1,c-14),min(len(d)-1,c+15); m=np.where(v[a:b]<=lim)[0] if b-a>2 else []; o.append(a+int(m[np.argmin(np.abs(m+a-c))]) if len(m) else None)
    return o
def recombine(r,R,i,im,t):
    """new line from words of this line and its neighbours (mostly the same writer), so sentences cannot be learned by heart"""
    C=CUT[id(R)]; I=[]; T=[]; W=0; m=r.randint(2,5); med=float(np.median(im))
    for n in range(m*3):
        if len(I)>=m or W>900: break
        j=i if not I else min(len(R.t)-1,max(0,i+r.randint(-12,12))); c=C[j]
        if c is None or R.k[j]!=R.k[i]: 
            if not I: return im,t
            continue
        q=im if j==i else R.img(j)
        if abs(float(np.median(q))-med)>35: continue
        w=R.t[j].split(' '); e=[0]+clean(q,c)+[q.shape[1]]
        if len(w)!=len(e)-1: 
            if not I: return im,t
            continue
        ok=[x for x in range(len(e)) if e[x] is not None]; x=r.randrange(len(ok)-1); y=min(len(ok)-1,x+r.randint(1,4)); a,b=ok[x],ok[y]; q=q[:,e[a]:e[b]]
        if q.shape[1]<8: continue
        I.append(q); T.append(' '.join(w[a:b])); W+=q.shape[1]
    if not I: return im,t
    o=[]
    for n,q in enumerate(I):
        if n: a,b=I[n-1][:,-2:].astype(np.float32),q[:,:2].astype(np.float32); g=r.randint(1,14); f=np.linspace(0,1,g)[None]; o.append(np.clip(np.percentile(a,70)*(1-f)+np.percentile(b,70)*f+np.random.normal(0,2,(48,g)),0,255).astype(np.uint8))
        o.append(q)
    return np.concatenate(o,1),' '.join(T)
def smooth(n,k,amp):
    """a gently wandering curve"""
    return cv2.resize(np.random.normal(0,amp,(1,k)).astype(np.float32),(n,1),interpolation=cv2.INTER_CUBIC)[0]
def augh(r,im):
    """handwriting varies far more than print: slant, wobbling baseline and size, uneven letter width, pen thickness, low resolution, shadows, ruled lines, hidden bits"""
    h,w=im.shape; bg=int(np.percentile(im,75)); k=max(3,w//70)
    if r.random()<.75:
        sh=r.gauss(0,.25); sh=max(-.7,min(.7,sh)); p=int(abs(sh)*h/2)+6; W=w+2*p; X,Y=np.meshgrid(np.arange(W,dtype=np.float32)-p,np.arange(h,dtype=np.float32)); mid=h/2
        X=X+(Y-mid)*sh+smooth(W,max(3,W//40),r.uniform(0,5))[None]
        Y=mid+(Y-mid)*(1+np.clip(smooth(W,k,r.uniform(0,.12)),-.3,.3))[None]*r.uniform(.95,1.12)+smooth(W,k,r.uniform(0,2.2))[None]+(np.arange(W)-W/2)[None]*r.gauss(0,1.5)/W
        if r.random()<.35: d=cv2.GaussianBlur(np.random.uniform(-1,1,(h,W)).astype(np.float32),(0,0),5)*r.uniform(5,18); e=cv2.GaussianBlur(np.random.uniform(-1,1,(h,W)).astype(np.float32),(0,0),5)*r.uniform(5,14); X=X+d; Y=Y+e
        im=cv2.remap(im,X.astype(np.float32),Y.astype(np.float32),cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT if min(int(im[:,:2].min()),int(im[:,-2:].min()))<bg-30 else cv2.BORDER_REPLICATE,borderValue=bg); w=W
    if r.random()<.35:      # pen thickness
        n=cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(3,3)); f=(cv2.erode if r.random()<.6 else cv2.dilate)(im,n); a=r.uniform(.3,1.); im=cv2.addWeighted(f,a,im,1-a,0)
    if r.random()<.2: q=r.uniform(.35,.75); im=cv2.resize(cv2.resize(im,(max(6,int(w*q)),max(16,int(h*q))),interpolation=cv2.INTER_AREA),(w,h),interpolation=cv2.INTER_LINEAR)
    if r.random()<.3: z=np.float32(im)+smooth(w,4,r.uniform(5,25))[None]+np.linspace(-1,1,h,dtype=np.float32)[:,None]*r.uniform(-15,15); im=np.clip(z,0,255).astype(np.uint8)
    if r.random()<.12:      # ruled paper
        im=im.copy(); y=r.randint(2,h-3); c=max(0,bg-r.randint(25,90)); s=r.uniform(-2,2); cv2.line(im,(0,int(y)),(w,int(y+s)),c,1,cv2.LINE_AA)
    if r.random()<.25 and w>=110:      # small hidden bits, never at the ends: read from context and shape together
        im=im.copy()
        for _ in range(r.randint(1,max(1,min(6,w//80)))): a,b=r.randint(4,14),r.randint(6,22); x,y=r.randint(28,w-28-a),r.randint(0,h-b); im[y:y+b,x:x+a]=bg
    return im
WIDE=float(os.environ.get('WIDE',1))
def wide(im):
    """a reader may be trained on stretched lines: more columns for squeezed writing"""
    return im if WIDE==1 else cv2.resize(im,(max(8,int(im.shape[1]*WIDE)),im.shape[0]),interpolation=cv2.INTER_LINEAR)
def faint(r,im):
    """a hard pencil or a pale pen, darkened again the way the app does it"""
    z=np.float32(im); a,b=np.percentile(z,(1,70)); c=b-a
    if c<60 or b<100: return im
    k=r.uniform(14,70); z=(z-b)*k/c+min(b,215)+np.random.normal(0,r.uniform(.6,2.6),z.shape); z=np.clip(np.round(z),0,255)
    if r.random()<.85: a,b=np.percentile(z,(1,70)); z=np.clip((z-b)*130/max(b-a,8)+max(b,200),0,255)
    return z.astype(np.uint8)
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
    if r.random()<.07: im=faint(r,im)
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
        for b in t['png'][:cap]: I.append(wide(fit(pad(cv2.imdecode(np.frombuffer(b,np.uint8),0)))))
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
    ini=torch.load(a.init,map_location='cpu')['ema'] if a.init else None; dp=a.deep or (deepof(ini) if ini else ''); net=Net(a.hf,len(cs)+1,dp).to(dev,memory_format=torch.channels_last); st0=0
    if ini and not deepof(ini): ini={k:v for k,v in ini.items() if not k.startswith('deep.')}
    if ini: z=net.load_state_dict(ini,strict=False); print('init',z); assert not z.unexpected_keys and all(k.startswith('deep.') for k in z.missing_keys)
    tea=None
    if a.teacher: tz=torch.load(a.teacher,map_location='cpu')['ema']; tea=Net(a.t_hf,len(cs)+1,deepof(tz)); tea.load_state_dict(tz); tea=tea.to(dev,memory_format=torch.channels_last).eval().requires_grad_(False)
    ema=copy.deepcopy(net).eval(); bb=list(net.bb.parameters()); rest=list(net.enc.parameters())+list(net.fc.parameters()); opt=torch.optim.AdamW([dict(params=bb,lr=a.lr*a.bb_lr,m=a.bb_lr),dict(params=rest,lr=a.lr,m=1.)]+([dict(params=list(net.deep.parameters()),lr=a.lr,m=a.deep_lr)] if net.deep is not None else []),weight_decay=a.wd,betas=(.9,.99),fused=dev=='cuda')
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
        deep=None
        if isinstance(z,tuple): z,deep=z
        lp=z.float().log_softmax(-1).transpose(0,1); kl=0.
        if tea is not None:
            with torch.no_grad(),torch.autocast(dev,dtype=torch.bfloat16 if (bf or dev=='cpu') else torch.float16,enabled=dev=='cuda'): zt=tea(x)
            lt=zt.float().log_softmax(-1).transpose(0,1); k=(lt.exp()*(lt-lp)).sum(-1).sum(0); nb=(lt.argmax(-1)>0).sum(0).clamp(min=1); kl=(k/nb**.5).mean()/3; tk+=float(kl.detach()) if (s+1)%10==0 else 0
        L=F.ctc_loss(lp,y,torch.full((len(t),),lp.shape[0],device=dev),yl,reduction='none',zero_infinity=True); L=((L*(yl>0))/yl.clamp(min=1)**.5).mean()/3; L=L+a.kd*kl
        if deep is not None:      # two readers in one run: each learns from the answers and from what both of them see together
            ld=deep.float().log_softmax(-1).transpose(0,1); Ld=F.ctc_loss(ld,y,torch.full((len(t),),ld.shape[0],device=dev),yl,reduction='none',zero_infinity=True); Ld=((Ld*(yl>0))/yl.clamp(min=1)**.5).mean()/3; early=s<a.solo
            with torch.no_grad(): T=lp.exp() if early else (lp.exp()+ld.exp())/2; nb=(T.argmax(-1)>0).sum(0).clamp(min=1)**.5
            km=lambda q:((T*((T+1e-8).log()-q)).sum(-1).sum(0)/nb).mean()/3; kd=km(ld); L=.5*L+.5*Ld+a.self_kd*(kd if early else kd+km(lp)); tk+=float(Ld.detach()) if (s+1)%10==0 else 0
        opt.zero_grad(set_to_none=True); sc.scale(L).backward(); sc.unscale_(opt); torch.nn.utils.clip_grad_norm_(net.parameters(),5.); sc.step(opt); sc.update(); s+=1; tl+=float(L.detach()) if s%10==0 else 0; n+=len(t)
        d=min(.9995,(1+s)/(20+s))
        with torch.no_grad():
            E,Q=list(ema.state_dict().values()),list(net.state_dict().values()); fe=[e for e in E if e.is_floating_point()]; fq=[q for e,q in zip(E,Q) if e.is_floating_point()]; torch._foreach_mul_(fe,d); torch._foreach_add_(fe,fq,alpha=1-d)
        if s%100==0: print(f'{s} loss {tl/10:.3f} kd {tk/10:.3f} {n/(time.time()-t0):.0f} img/s {(time.time()-T0)/60:.1f}min lr {f*a.lr:.1e}',flush=True); tl=n=tk=0; t0=time.time()
        end=s>=a.steps or (time.time()-T0)/60>=a.minutes
        if s%a.eval_every==0 or end:
            save(s)                                     # first of all: nothing after this line can cost the training
            try:
                R=evaluate(ema,a.root,cs,dev,sets); print('EVAL',s,json.dumps({k:[v['CER'],v['exact']] for k,v in R.items()}),flush=True)
                if ema.deep is not None:
                    dd=ema.deep; ema.deep=None
                    try: R=evaluate(ema,a.root,cs,dev,sets)
                    finally: ema.deep=dd
                    print('EVAL_SMALLER',s,json.dumps({k:[v['CER'],v['exact']] for k,v in R.items()}),flush=True)
            except Exception as x: print('EVAL FAILED',s,repr(x)[:300],flush=True)
            t0=time.time(); n=0
        elif s%1000==0: save(s)
        if end: break
if __name__=='__main__': main()
