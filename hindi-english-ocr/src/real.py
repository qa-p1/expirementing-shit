"""Real handwriting/print -> shards. Hindi words are also joined into lines written by one person."""
import sys; sys.path.insert(0,'src')
from shard import *; from synth import degrade,paper,rules
import random,glob,unicodedata,re,pyarrow.parquet as pq,io
from multiprocessing import Pool
CH=set(open('data/charset.txt').read().rstrip('\n'))
def nt(s): return re.sub(r'\s+',' ',unicodedata.normalize('NFC',s).translate(str.maketrans({'‘':"'",'’':"'",'“':'"','”':'"','–':'-','—':'-','\u200c':None,'\u200d':None,'\xa0':' ','|':'।' if any('\u0900'<=c<='\u097f' for c in s) else '|'}))).strip()
def gt(d,f):
    out=[]
    for l in open(d+f,encoding='utf8'):
        p=l.rstrip('\n').split('\t') if '\t' in l else l.split(None,1)
        if len(p)>1 and set(nt(p[1]))<=CH and nt(p[1]): out.append((d+p[0],nt(p[1])))
    return out
def ink(im):   # flatten paper: ink darkness 0..1
    g=im.astype(np.float32); bg=cv2.blur(cv2.dilate(im,np.ones((15,15),np.uint8)),(31,31)).astype(np.float32); a=np.clip((bg-g)/np.maximum(bg,1),0,1); m=np.percentile(a,99.3); a=np.clip((a/max(m,.12)-.22)/.78,0,1)
    n,lab,st,_=cv2.connectedComponentsWithStats((a>.35).astype(np.uint8),connectivity=8); h,w=a.shape; keep=np.zeros(n,bool)
    for j in range(1,n):
        x,y,ww,hh,ar=st[j]; edge=(y<=2 or y+hh>=h-2) and hh<h*.16 or (x<=2 or x+ww>=w-2) and ww<w*.04; keep[j]=ar>=6 and not edge
    k=keep[lab]
    if not k.any(): return a
    ys,xs=np.where(k); a=a*cv2.dilate(k.astype(np.uint8),np.ones((5,5),np.uint8)); return a[max(0,ys.min()-1):ys.max()+2,max(0,xs.min()-1):xs.max()+2]
def hiw(a):
    i,n=a; r=random.Random(i); np.random.seed(i); cv2.setNumThreads(1); by={}
    for p,t in gt('data/raw/hiw/x/train/','train_gt.txt'): by.setdefault(p.split('/images/')[1].split('/')[0],[]).append((p,t))
    W=Writer(f'data/shards/hiw_{i:02}'); k=0; ws=list(by); wt=[len(by[w])**.5 for w in ws]
    while k<n:
        L=by[r.choices(ws,wt)[0]]; m=r.choice([1,1,1,1,1,2,2,2,3,3,4,5,6,8]); X=[]
        for p,t in r.sample(L,m):
            im=cv2.imread(p,0)
            if im is None: continue
            h,w=im.shape; s=72/h; X.append((cv2.resize(im,(max(6,int(w*s)),72),interpolation=cv2.INTER_AREA),t))
        if not X: continue
        if len(X)==1 and r.random()<.35: im=X[0][0].astype(np.float32); t=X[0][1]
        else:
            Q=[ink(x) for x,_ in X]; sz=r.uniform(.8,1.1); Q=[cv2.resize(q,(max(3,int(q.shape[1]*sz*(z:=r.uniform(.92,1.08)))),max(3,int(q.shape[0]*sz*z)))) for q in Q]
            top=[int(q.shape[0]*r.uniform(.25,.32)) for q in Q]; up=max(top); dn=max(q.shape[0]-u for q,u in zip(Q,top)); p0,p1=r.randint(1,12),r.randint(1,12); H=up+dn+p0+p1; gap=[r.randint(5,26) for _ in Q]; x0=r.randint(1,14); w=x0+sum(q.shape[1] for q in Q)+sum(gap[:-1])+r.randint(1,14); A=np.zeros((H,w),np.float32); dr=r.uniform(-.02,.02)
            for q,u,g in zip(Q,top,gap):
                y=int(np.clip(p0+up-u+dr*x0+r.uniform(-2,2),0,H-q.shape[0])); A[y:y+q.shape[0],x0:x0+q.shape[1]]=np.maximum(A[y:y+q.shape[0],x0:x0+q.shape[1]],q[:H,:]); x0+=q.shape[1]+g
            A=np.clip(A*r.uniform(1.,1.6),0,1); 
            if r.random()<.3: A=(cv2.dilate if r.random()<.6 else cv2.erode)(A,np.ones((2,2),np.uint8))
            bg=paper(r,H,w); im=bg*(1-A)+r.uniform(5,.55*bg.mean())*A; t=' '.join(t for _,t in X); 
            if r.random()<.4: rules(r,im,60)
            if r.random()<.10: cv2.line(im,(r.randint(0,w//3),r.randint(H//3,H-1)),(r.randint(w//2,w-1),r.randint(0,H*2//3)),r.uniform(60,170),r.randint(1,3))
        if im.shape[1]/im.shape[0]*48>1600: continue
        W.add(degrade(r,im),t,'hand_hi',85); k+=1
    return ('hiw',W.close())
def simple(a):
    kind,src=a; cv2.setNumThreads(1); r=random.Random(5); np.random.seed(5); name=kind if isinstance(src,str) and kind!='imgur' and kind!='hel' else kind+'_'+src.split('/')[-1].split('.')[0][-24:]
    W=Writer('data/shards/'+name)
    def put(im,t,k):
        t=nt(t)
        if im is not None and t and set(t)<=CH and min(im.shape[:2])>7 and im.shape[1]/im.shape[0]*48<1600 and im.shape[1]/im.shape[0]*48/4>len(t)*.9: W.add(im,t,k,90)
    dec=lambda b:cv2.imdecode(np.frombuffer(b,np.uint8),0)
    if kind=='mozhi': [put(cv2.imread(p,0),t,'real_print_hi') for p,t in gt('data/raw/mozhi/x/train/','train_gt.txt')]
    elif kind=='str12': [put(cv2.imread(p,0),t,'scene_hi') for p,t in gt('data/raw/str12/x/train/','train_gt.txt')]
    elif kind=='gnhk':
        d=pq.read_table('data/train_gnhk.parquet').to_pydict(); [put(dec(b),t,'hand_en') for b,t in zip(d['png'],d['text'])]
    else:
        P=pq.ParquetFile(src); c=P.schema_arrow.names; tc=next(x for x in('text','reference','label','transcription','word','gt','content_style') if x in c); ic='image' if 'image' in c else next(x for x in c if 'im' in x.lower())
        for b in P.iter_batches(200,columns=[ic,tc]):
            for q in b.to_pylist():
                if q[ic]: put(dec(q[ic]['bytes'] if isinstance(q[ic],dict) else q[ic]),q[tc] or '',{'iam_tr':'hand_en','imgur':'hand_en','hel':'real_print'}[kind])
    return (name,W.close())
if __name__=='__main__':
    J=[]
    for w in sys.argv[2:]:
        if w=='hiw': J+=[(hiw,(i,30000)) for i in range(12)]
        elif w=='iam': J+=[(simple,('iam_tr','data/raw/iam_train.parquet')),]
        elif w in('imgur','hel'): J+=[(simple,(w,f)) for f in sorted(glob.glob(f'data/raw/{w}/*.parquet'))]
        else: J.append((simple,(w,'')))
    with Pool(int(sys.argv[1])) as P:
        for x in [P.apply_async(f,(a,)) for f,a in J]: print(x.get(),flush=True)
