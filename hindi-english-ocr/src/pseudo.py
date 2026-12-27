"""Self-labelling of real Hindi handwriting: CTC prefix beam search + word-frequency prior, keep only confident readings.
usage: pseudo.py CKPT WILD_DIR OUTPREFIX [--test parquet]"""
import sys,os,io,json,time,math,tarfile,re,collections,glob; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
import numpy as np,cv2; from multiprocessing import Pool
REJ=int(os.environ.get('REJ','0')); AL=.45; OOV=-17.; LM=None; CS=None
def lexicon(root):
    c=collections.Counter()
    for l in open(root+'/data/hi.txt',encoding='utf8'): c.update(re.findall(r'[\u0900-\u0963\u0966-\u097f]+',l))
    n=sum(c.values()); return {w:math.log(k/n) for w,k in c.items() if k>=2}
def init(root):
    global LM,CS; from common import norm; CS=open(f'{root}/data/charset.txt',encoding='utf8').read().rstrip('\n'); LM=lexicon(root)
def prior(w):
    if not w: return -30.
    v=LM.get(w.strip('।,.-:;()"\''))
    if v is not None: return v
    return -13. if re.fullmatch(r'[\d.,/%-]+',w) else OOV-.4*len(w)
def beam(P,B=8,K=6):
    """P: T x C probabilities -> [(text, log ctc prob)]"""
    b={():(1.,0.)}; sc=0.
    for p in P:
        if p[0]>.9995: 
            b={k:((x+y)*p[0],0.) for k,(x,y) in b.items()}; continue
        top=[c for c in np.argpartition(-p,K)[:K] if p[c]>1e-4 and c]; n={}
        for k,(pb,pn) in b.items():
            q=n.get(k,(0.,0.)); l=k[-1] if k else -1; n[k]=(q[0]+(pb+pn)*p[0],q[1]+(pn*p[l] if k else 0.))
            for c in top:
                kk=k+(int(c),); q=n.get(kk,(0.,0.)); n[kk]=(q[0],q[1]+p[c]*(pb if c==l else pb+pn))
        b=dict(sorted(n.items(),key=lambda z:-sum(z[1]))[:B]); m=max(sum(v) for v in b.values()); b={k:(x/m,y/m) for k,(x,y) in b.items()}; sc+=math.log(m)
    return [(''.join(CS[c-1] for c in k),math.log(max(1e-300,sum(v)))+sc) for k,v in b.items()]
def pick(P):
    """-> text, posterior (with word prior), greedy text, ctc log prob per char, in-lexicon"""
    h=beam(P.astype(np.float64)); g=max(h,key=lambda z:z[1])[0]; s=[(t,l+AL*prior(t),l) for t,l in h]; m=max(x[1] for x in s); Z=sum(math.exp(x[1]-m) for x in s); t,_,l=max(s,key=lambda x:x[1]); return t,1/Z,g,l/max(1,len(t)),t.strip('।,.-:;()"\'') in LM
def job(a): return [pick(p) for p in a]
def main():
    import torch,argparse; av=sys.argv[1:]; sys.argv=sys.argv[:1]; import train; from shard import fit,Writer; ck,wild,out=av[:3]; root=os.path.dirname(os.path.dirname(os.path.abspath(__file__))); dev='cuda' if torch.cuda.is_available() else 'cpu'
    init(root); pool=Pool(int(os.environ.get('NP','10')),init,(root,)); z=torch.load(ck,map_location='cpu',weights_only=True); net=train.Net(root+'/models/'+os.environ.get('HF','PP-OCRv6_small_rec_st'),len(CS)+1); net.load_state_dict(z['ema']); net.to(dev).eval()
    def probs(I):
        o=sorted(range(len(I)),key=lambda i:I[i].shape[1]); R=[None]*len(I)
        gr=[]
        for i in o:
            if gr and len(gr[-1])<256 and I[gr[-1][0]].shape[1]//16==I[i].shape[1]//16: gr[-1].append(i)
            else: gr.append([i])
        for q in gr:
            W=(max(I[i].shape[1] for i in q)+15)//8*8; x=np.full((len(q),48,W),127,np.uint8)
            for k,i in enumerate(q): x[k,:,:I[i].shape[1]]=I[i]
            with torch.no_grad(),torch.autocast(dev,dtype=torch.bfloat16,enabled=dev=='cuda'): p=net(((torch.from_numpy(x).to(dev).float()/255-.5)/.5)[:,None])
            p=p.float().softmax(-1).cpu().numpy().astype(np.float32)
            for k,i in enumerate(q): R[i]=p[k][:I[i].shape[1]//4+1]
        return R
    if '--test' in av:
        import pyarrow.parquet as pq; from common import score
        for f in av[av.index('--test')+1:]:
            t=pq.read_table(f).to_pydict(); I=[fit(cv2.imdecode(np.frombuffer(b,np.uint8),0)) for b in t['png']]; r=job(probs(I)); 
            print(f.split('/')[-1],'greedy',score([x[2] for x in r],t['text']),'dictionary',score([x[0] for x in r],t['text']))
            for lo in (0,.5,.8,.9,.97):
                k=[i for i,x in enumerate(r) if x[1]>=lo and x[3]>-.7]
                if k: print('  keep if >=',lo,f'{100*len(k)/len(r):.0f}% kept',score([r[i][0] for i in k],[t['text'][i] for i in k]))
        return
    T0=time.time(); n=0; tot=0; pend=[]; mins=float(os.environ.get('MINS','99'))
    def flush(W,item):
        nonlocal tot
        A,G=item
        for (t,c,g,l,lx),im in zip((x for y in A.get() for x in y),G):
            if t and c>=float(os.environ.get('CONF','.93')) and l>-.7 and (lx or (c>.97 and l>-.12 and len(t)>1)): W.add(im,t,'wild_hi',88); tot+=1
            elif REJ and im.shape[1]>=16: W.add(im,'','wild_u',88)
    for f in [f for f in sorted(glob.glob(wild+'/*.tar')) if re.search(os.environ.get('TARS','.'),os.path.basename(f))]:
        W=Writer(f'{out}_{os.path.basename(f)[:-4]}'); G=[]; 
        def go(G): p=probs(G); pend.append((pool.map_async(job,[p[i:i+128] for i in range(0,len(p),128)]),G))
        for x in (t:=tarfile.open(f)):
            if not x.isfile(): continue
            g=cv2.imdecode(np.frombuffer(t.extractfile(x).read(),np.uint8),0)
            if g is None or min(g.shape)<12 or g.shape[1]>14*g.shape[0]: continue
            G.append(fit(g)); n+=1
            if len(G)==4096: go(G); G=[]
            while len(pend)>3: flush(W,pend.pop(0))
        if G: go(G)
        while pend: flush(W,pend.pop(0))
        W.close(); print(f'{os.path.basename(f)} seen {n} kept {tot} ({100*tot/max(1,n):.0f}%) {n/(time.time()-T0):.0f} words/s',flush=True)
        if (time.time()-T0)/60>mins: break
    print('LABELLED',tot)
if __name__=='__main__': main()
