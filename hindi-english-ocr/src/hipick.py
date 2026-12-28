"""votes of three readers + a word list -> Hindi training words. usage: hipick.py"""
import sys,json,glob,re,collections,unicodedata,random;sys.path.insert(0,'src');from shard import *;import pyarrow.parquet as pq
CS=set(open('data/charset.txt',encoding='utf8').read().rstrip('\n'));f=collections.Counter()
for l in open('data/hi.txt',encoding='utf8'):f.update(re.findall(r'[\u0900-\u097f]+',l))
V={w for w,c in f.items() if c>=4 and len(w)>1};print('word list',len(V));core=lambda s:re.sub(r'^[^\w\u0900-\u097f]+|[^\w\u0900-\u097f]+$','',s.replace('।',' ').strip())
def known(t):
    w=re.findall(r'[\u0900-\u097f]+',t);return bool(w) and all(x in V for x in w)
C=collections.Counter();X=[];k=0;W=Writer('data/shards/hiv_00')
for j in sorted(glob.glob('data/lines/hv_*.json')):
    n=j.split('hv_')[1][:-5];A=json.load(open(j));P=pq.read_table(f'data/lines/hiw_{n}.parquet',columns=['png']).to_pydict()['png']
    for z,p in zip(A,P):
        C['all']+=1;T=[unicodedata.normalize('NFC',x[0].strip()) for x in z];c=[x[1] for x in z];m,q=collections.Counter(T).most_common(1)[0];t=None
        if not m or len(core(m))<1 or any(a not in CS for a in m):C['empty']+=1;continue
        hi=bool(re.search('[\u0900-\u097f]',m))
        if q==3 and (max(c)>.9 if hi and known(m) else min(c)>.93):t=m;C['three agree']+=1
        elif q==2 and hi and known(m):t=m;C['two agree, real word']+=1
        elif hi:      # the readers disagree: a real word that only one of them saw, close to what the others saw
            K={x for x in T if known(x) and len(core(x))>2}
            if len(K)==1:
                x=K.pop()
                if c[T.index(x)]>.86:t=x;C['one real word']+=1
        if t is None:C['left out']+=1;continue
        if q<3 and len(X)<3000:X.append((t,T))
        W.add(cv2.imdecode(np.frombuffer(p,np.uint8),0),t,'wild_v')
        if len(W.t)>=30000:W.close();k+=1;W=Writer(f'data/shards/hiv_{k:02d}')
W.close();print(dict(C))
for x in random.Random(3).sample(X,24):print(x)
