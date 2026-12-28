"""SSL-HWD (Apache 2.0, 835 writers, hand-checked words): a sample per writer read out of the web zip. 40 writers are exam only.
usage: sslhwd.py ZIPINDEX.pkl PART PARTS [words per writer]"""
import sys,pickle,io,random,csv,re,collections,zlib,struct,json,os;sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
from webzip import Web;from shard import *;from concurrent.futures import ThreadPoolExecutor;import threading,cv2
U='https://huggingface.co/datasets/RKK01/SSL-HWD-Words/resolve/main/SSL-HWD-Words(Labeled).zip'
part,parts=int(sys.argv[2]),int(sys.argv[3]);PER=int(sys.argv[4]) if len(sys.argv)>4 else 700
L=pickle.load(open(sys.argv[1],'rb'));CS=set(open('data/charset.txt',encoding='utf8').read().rstrip('\n'))
by=collections.defaultdict(list);cs={}
for f,o,c,s,m in L:
    d=f.split('/')[1] if f.count('/')>1 else ''
    if f.endswith('.csv'):cs[d]=(o,c)
    elif f.endswith('.png'):by[d].append((o,c,f.rsplit('/',1)[1]))
R=random.Random(77);W=sorted(d for d in by if d in cs and len(by[d])>=20);big=[d for d in W if len(by[d])>=300];EX=set(R.sample(big,40));cv2.setNumThreads(1)
tl=threading.local()
def web():
    if not hasattr(tl,'w'):tl.w=Web(U)
    return tl.w
def raw(buf,o,base,c):p=o-base;n,x=struct.unpack('<HH',buf[p+26:p+30]);return zlib.decompress(buf[p+30+n+x:p+30+n+x+c],-15)
def job(d):
    r=random.Random(d);w=web();o,c=cs[d];T=dict(x[:2] for x in csv.reader(io.StringIO(raw(w.get(o,o+c+600),o,o,c).decode('utf8','replace'))) if len(x)>=2)
    I=sorted(by[d]);n=len(I);B=[list(range(a,min(n,a+60))) for a in range(0,n,60)];r.shuffle(B);seen=collections.Counter();out=[]
    for b in B:
        if len(out)>=PER:break
        k=[]
        for i in b:
            t=T.get(I[i][2],'').strip()
            if not t or any(x not in CS for x in t) or len(t)>40:continue
            q=t.lower();rare=.5**max(0,seen[q]-1) if len(q)>3 or re.search(r'\d',q) else .35**seen[q]
            if r.random()<max(.02,rare):seen[q]+=1;k.append((i,t))
        if not k:continue
        lo=I[k[0][0]][0];hi=I[k[-1][0]];hi=hi[0]+hi[1]+400;buf=w.get(lo,hi)
        for i,t in k:
            try:im=cv2.imdecode(np.frombuffer(raw(buf,I[i][0],lo,I[i][1]),np.uint8),1);assert im is not None and min(im.shape[:2])>=8
            except Exception:continue
            out.append((im,t))
    return d,[(fit(cv2.cvtColor(im,cv2.COLOR_BGR2GRAY)),t) for im,t in out[:PER]]
if __name__=='__main__':
    me=W[part::parts];X=Writer(f'data/shards/ssl_{part:02d}');E=Writer(f'data/hold/ssl_{part:02d}');n=e=0
    with ThreadPoolExecutor(5) as p:
        for k,(d,o) in enumerate(p.map(job,me)):
            for im,t in o:(E if d in EX else X).add(im,t,'word_ssl')
            if d in EX:e+=len(o)
            else:n+=len(o)
            if k%40==39:print(part,k+1,'writers',n,'words',e,'exam',flush=True)
    print('DONE',part,X.close(),E.close(),flush=True)
