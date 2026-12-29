"""choose hard, unlabelled lines and pack them for labelling elsewhere. usage: duetpack.py OFFICE PHOTO HINDI   (numbers of lines wanted)"""
import sys,json,glob,re,os,random,gzip,collections,unicodedata,hashlib;sys.path.insert(0,'src');import numpy as np,cv2,pyarrow.parquet as pq,torch;from handprint import load,prep
from multiprocessing import Pool
O=sys.argv[4] if len(sys.argv)>4 else '/home/user/duet/pack';want=dict(zip(('office','photo','hindi'),map(int,sys.argv[1:4])));r=random.Random(7);nz=lambda s:re.sub(r'[\W_]','',(s or '').lower())
grey=lambda b:cv2.imdecode(np.frombuffer(b,np.uint8),0)
def thumb(im):
    t=cv2.resize(im,(48,12),interpolation=cv2.INTER_AREA).astype(np.float32).ravel();t-=t.mean();return t/(np.linalg.norm(t)+1e-6)
def english(T,least):
    """most longer words of the best reading are English (other languages are of no use here)"""
    if any(re.search('[à-öø-ÿ¿¡ßœ]',x.lower()) for x in T):return False
    b=0
    for x in T:
        w=[q for q in re.findall('[a-z]+',x.lower()) if len(q)>2]
        if len(w)<2:return True
        b=max(b,sum(q in EN for q in w)/len(w))
    return b>=least
_c=collections.Counter(w for i,l in enumerate(open('data/en.txt',encoding='utf8')) if i<400000 for w in re.findall('[a-z]+',l.lower()));EN={w for w,n in _c.items() if n>=12};del _c
def office(f):
    torch.set_num_threads(1);m=load('data/office/sort2.pt');m2=load();T=pq.read_table(f).to_pylist();I=[grey(x['png']) for x in T];o=[]
    with torch.no_grad():z=np.concatenate([m(torch.tensor(np.stack([prep(i) for i in I[k:k+64]]))[:,None]).sigmoid().numpy() for k in range(0,len(I),64)])
    for x,im,v in zip(T,I,z):
        h,w=im.shape
        if v>.8 and english([x['text']],.3) and h>=22 and w>=34 and w<34*h and np.mean(im<np.percentile(im,90)*.6)<.45:o.append(('office',x['doc'],x['png'],[x['text']],x['score'],thumb(im)))
    return o
def photo(f):
    a=f.replace('max_','ans_');B=json.load(open(f));A=json.load(open(a));T=pq.read_table(f.replace('max_','ask_').replace('.json','.parquet')).to_pylist();o=[]
    for b,q,x in zip(B,A,T):
        g=(b or [''])[0];t=(q or [''])[0] or ''
        if nz(g)==nz(t) and nz(g) or len(nz(g))<2 or t.startswith('ERR') or not english([y for y in (g,t) if y],.5):continue
        im=grey(x['png']);h,w=im.shape
        if h<18 or w<40 or w>34*h or im.std()<8:continue
        o.append(('photo',x['page'],x['png'],[y for y in {g,t,x['fast']} if y],0,thumb(im)))
    return o
def hindi(f):
    n=f.split('hv_')[1][:-5]
    if n=='te':return []
    torch.set_num_threads(1);m=load();V=json.load(open(f));T=pq.read_table(f'data/lines/hiw_{n}.parquet').to_pylist();o=[]
    for z,x in zip(V,T):
        t=[unicodedata.normalize('NFC',y[0].strip()) for y in z]
        if len(set(t))<2 or sum(bool(re.search('[ऀ-ॿ]',y)) for y in t)<2:continue
        im=grey(x['png']);h,w=im.shape
        if h<16 or w<16 or w>16*h or im.std()<8:continue
        o.append(('hindi',str(x['page']),x['png'],[y for y in set(t) if y],3-len(set(t)),thumb(im)))
    with torch.no_grad():z=np.concatenate([m(torch.tensor(np.stack([prep(grey(x[2])) for x in o[k:k+128]]))[:,None]).sigmoid().numpy() for k in range(0,len(o),128)])
    return [x for x,v in zip(o,z) if v>.7]
if __name__=='__main__':
    X={}
    with Pool(4) as p:
        for k,fn,g in (('office',office,'data/office/of_*.parquet'),('photo',photo,'data/lines/max_*.json'),('hindi',hindi,'data/lines/hv_*.json')):X[k]=[x for l in p.imap(fn,sorted(glob.glob(g))) for x in l];print(k,'candidates',len(X[k]),'from',len({x[1] for x in X[k]}),'pages',flush=True)
    E=[]                                   # nothing that stands in an exam
    for f in glob.glob('data/test/*.parquet'):
        try:c=pq.read_table(f,columns=['png'])['png'].to_pylist()
        except Exception:continue
        E+=[thumb(grey(b)) for b in c]
    for f in glob.glob('/tmp/claude-0/s/202613888399/scratchpad/openkey/*.png'):E.append(thumb(cv2.imread(f,0)))
    E=np.stack(E);print('exam pictures',len(E));cap=dict(office=9,photo=16,hindi=12);P={}
    for k,Z in X.items():
        r.shuffle(Z);T=np.stack([x[5] for x in Z]);bad=np.concatenate([(T[i:i+2000]@E.T).max(1)>.97 for i in range(0,len(T),2000)]);n=collections.Counter();seen=set();o=[]
        for x,b,t in zip(Z,bad,T):
            key=(t*6).round().astype(np.int8).tobytes()
            if b or key in seen or n[x[1]]>=cap[k]:continue
            seen.add(key);n[x[1]]+=1;o.append(x)
        if k=='office':o.sort(key=lambda x:n[x[1]]>14)
        P[k]=o[:want[k]];r.shuffle(P[k]);print(k,'in an exam or too alike',int(bad.sum()),'usable',len(o),'taken',len(P[k]),'from',len({x[1] for x in P[k]}),'pages')
    K=json.load(open('data/office/known.json')) if os.path.exists('data/office/known.json') else {}
    per=dict(office=30,photo=24,hindi=60);Q={k:[] for k in P};key={}
    import base64
    for k in P:
        kn=[('known',a,base64.b64decode(b),[],0) for a,b in K.get(k,[])];r.shuffle(kn);m=per[k];L=P[k]
        while L:
            s=L[:m-1] if kn else L[:m];L=L[len(s):]
            if kn and len(s)>8:s=s+[kn.pop()]
            r.shuffle(s);Q[k].append(s)
    N=sum(map(len,Q.values()));order=[]   # every batch holds a fair share of all three
    for k in Q:order+=[((i+.5)/len(Q[k]),k,s) for i,s in enumerate(Q[k])]
    order.sort(key=lambda x:x[0]);S=[];H=[];M=[];no=0;os.makedirs(O,exist_ok=True)
    for f in glob.glob(O+'/*'):os.remove(f)
    w=open(f'{O}/pictures_{no:02d}.bin','wb')
    for si,(_,k,s) in enumerate(order):
        it=[];hi=[];me=[]
        if w.tell()>4e7:w.close();no+=1;w=open(f'{O}/pictures_{no:02d}.bin','wb')
        for j,x in enumerate(s):
            im=grey(x[2]);b=x[2]
            if im.shape[0]>80:im=cv2.resize(im,(round(im.shape[1]*80/im.shape[0]),80),interpolation=cv2.INTER_AREA)
            c=cv2.imencode('.jpg',im,[1,85])[1].tobytes()
            if len(c)<len(b) or b[:2]!=b'\xff\xd8':b=min((c,cv2.imencode('.png',im)[1].tobytes()),key=len)
            it.append([os.path.basename(w.name),w.tell(),len(b),im.shape[1],im.shape[0]]);w.write(b);hi.append(x[3]);me.append(x[1])
            if x[0]=='known':key[f'{si+1}.{j+1}']=x[1];hi[-1]=[];me[-1]=''
        S.append([k,it]);H.append(hi);M.append(me)
    w.close();json.dump(dict(per_batch=4,sheets=S),gzip.open(f'{O}/index.json.gz','wt'));json.dump(H,gzip.open(f'{O}/hints.json.gz','wt'),ensure_ascii=False);json.dump(M,gzip.open('data/office/pages.json.gz','wt'));json.dump(key,open('data/office/key.json','w'),ensure_ascii=False)
    print('sheets',{k:len(v) for k,v in Q.items()},'lines',sum(len(i) for _,i in S),'known',len(key),'MB',round(sum(os.path.getsize(f) for f in glob.glob(O+'/*'))/1e6))
