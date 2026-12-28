import sys,re,unicodedata,cv2,numpy as np;sys.path.insert(0,'src');from ourrec import Our;from common import score;import pyarrow.parquet as pq;from concurrent.futures import ThreadPoolExecutor
r=Our(sys.argv[1],1)
soft=lambda s:re.sub(r'\s+','',''.join(c for c in s.lower() if not unicodedata.category(c).startswith('P') and c not in '|।'))
def lev(a,b):
    d=list(range(len(b)+1))
    for i,x in enumerate(a,1):
        p,d[0]=d[0],i
        for j,y in enumerate(b,1):p,d[j]=d[j],min(d[j]+1,d[j-1]+1,p+(x!=y))
    return d[-1]
def f(s):
    T=pq.read_table(f'data/test/{s}.parquet').to_pydict();n=int(sys.argv[2]);t=T['text'][:n];g=[r(cv2.imdecode(np.frombuffer(b,np.uint8),0))[0] for b in T['png'][:n]]
    e=[lev(a,b) for a,b in zip(t,g)];N=sum(map(len,t));k=sorted(range(len(t)),key=lambda i:-e[i]);top=sum(e[i] for i in k[:len(t)//10])
    so=sum(lev(soft(a),soft(b)) for a,b in zip(t,g))/max(1,sum(len(soft(a)) for a in t))
    return s,round(100*sum(e)/N,2),'letters only',round(100*so,2),'share of errors in the worst tenth of lines',round(100*top/max(1,sum(e))),[(i,t[i],g[i]) for i in k[:9]]
with ThreadPoolExecutor(4) as e:
    for x in e.map(f,sys.argv[3:]):print(*x[:-1]);[print('   ',*y,sep=' | ') for y in x[-1]]
