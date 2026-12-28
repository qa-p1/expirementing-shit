"""Optional dictionary decoder: CTC prefix beam search with a word-frequency prior for Hindi + English. Word list ships as one small zlib file."""
import re,math,zlib,collections,sys
import numpy as np
def build(out,nh=60000,ne=40000):
    H,E=collections.Counter(),collections.Counter()
    for l in open('data/hi.txt',encoding='utf8'): H.update(re.findall(r'[\u0900-\u0963\u0970-\u097f]+',l))
    for l in open('data/en.txt',encoding='utf8'): E.update(re.findall(r"[a-z]+(?:'[a-z]+)?",l.lower()))
    s=[]
    for c,n in((H,nh),(E,ne)): N=sum(c.values()); d=collections.defaultdict(list); [d[int(round(-2*math.log(k/N)))].append(w) for w,k in c.most_common(n) if k>=3]; s.append('\n'.join(f'{q} '+' '.join(sorted(ws)) for q,ws in sorted(d.items())))
    b=zlib.compress('\n\n'.join(s).encode(),9); open(out,'wb').write(b); return len(b)
AFTER=set('pcs pic mtr mts doz box set nos pkt bag ltr gms inch feet days hrs min year yrs mm cm'.split())
def odd(w):
    """a digit in the middle of a word, or one stuck to its front: sch6me, 2inc"""
    n=len(re.findall(r'[0-9]',w)); m=re.fullmatch(r'[0-9]([A-Za-z]{3,})',w)
    return bool(n) and len(re.findall('[A-Za-z]',w))>=2*n and bool(re.fullmatch('[A-Za-z0-9]+',w)) and bool(re.search('[A-Za-z][0-9]+[A-Za-z]',w) or m and m[1].lower() not in AFTER)
class Lex:
    def __init__(s,path,al=.35,oov=-15.):
        s.al,s.oov=al,oov; s.d={}
        for part in zlib.decompress(open(path,'rb').read()).decode().split('\n\n'):
            for l in part.split('\n'): q,*w=l.split(' '); v=-int(q)/2; s.d.update((x,v) for x in w)
    def word(s,w):
        w=w.strip('।,.-:;()"\'!?/|*')
        if odd(w): return s.oov-.25*len(w)
        if not w or re.search(r'\d',w) or not re.search(r'[A-Za-z\u0900-\u097f]',w): return -9.
        v=s.d.get(w); v=v if v is not None else s.d.get(w.lower())
        return v if v is not None else s.oov-.25*len(w)
    def __call__(s,P,cs,B=10,K=5):
        """P: T x C probabilities, cs[0]='' blank"""
        b={'':(1.,0.,0.)}; sp=' '   # text -> p_blank, p_nonblank, prior of finished words
        for p in P:
            if p[0]>.9995: b={k:((x+y)*p[0],0.,l) for k,(x,y,l) in b.items()}; continue
            top=[c for c in np.argpartition(-p,K)[:K] if c and p[c]>1e-3]; n={}
            for k,(pb,pn,l) in b.items():
                last=k[-1] if k else None; q=n.get(k,(0.,0.,l)); n[k]=(q[0]+(pb+pn)*p[0],q[1],l)
                for c in top:
                    ch=cs[c]
                    if ch==last: q=n[k]; n[k]=(q[0],q[1]+pn*p[c],l); add=pb*p[c]
                    else: add=(pb+pn)*p[c]
                    if add<=0: continue
                    kk=k+ch; q=n.get(kk)
                    if q is None: q=(0.,0.,l+s.al*s.word(k.rsplit(' ',1)[-1]) if ch==sp and last!=sp else l)
                    n[kk]=(q[0],q[1]+add,q[2])
            z=sorted(n.items(),key=lambda x:-(math.log(x[1][0]+x[1][1]+1e-300)+x[1][2]))[:B]; m=max(v[0]+v[1] for _,v in z); b={k:(x/m,y/m,l) for k,(x,y,l) in z}
        return max(b.items(),key=lambda x:math.log(x[1][0]+x[1][1]+1e-300)+x[1][2]+s.al*s.word(x[0].rsplit(' ',1)[-1]))[0]
if __name__=='__main__':
    import os,cv2,pyarrow.parquet as pq; sys.path.insert(0,'src'); from common import score; from ourrec import Our; from shard import Reader
    print('dictionary',build('exp/words.bin')/1e6,'MB'); r=Our(sys.argv[1],1); n=int(sys.argv[2])
    def probs(im):
        w=max(8,min(2400,round(im.shape[1]*48/im.shape[0]))); im=cv2.resize(im,(w,48),interpolation=cv2.INTER_AREA if im.shape[0]>48 else cv2.INTER_CUBIC); im=cv2.copyMakeBorder(im,0,0,0,(-w)%8+8,cv2.BORDER_CONSTANT,value=127); return r.s.run(None,{'x':((im.astype(np.float32)/255-.5)/.5)[None,None]})[0][0][:w//4+1].astype(np.float64)
    import time
    for name in sys.argv[3].split(','):
        t=pq.read_table(f'data/test/{name}.parquet').to_pydict(); Q=[probs(cv2.imdecode(np.frombuffer(b,np.uint8),0)) for b in t['png'][:n]]; G=t['text'][:n]
        def greedy(p): k=p.argmax(1); return ''.join(r.c[a] for i,a in enumerate(k) if a and (i==0 or a!=k[i-1]))
        o=[('plain',score([greedy(p) for p in Q],G))]
        for al in (.15,.3,.45): L=Lex('exp/words.bin',al); T=time.time(); o.append((f'dict {al}',score([L(p,r.c) for p in Q],G))); T=time.time()-T
        print(name,' | '.join(f"{a} {s['CER']}/{float(s['exact'])}" for a,s in o),f'{1000*T/len(Q):.0f} ms/line',flush=True)
