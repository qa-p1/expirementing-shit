"""same exam pictures, several models: letters wrong in %. usage: versus.py N SET,SET MODEL MODEL .."""
import sys;sys.path.insert(0,'src');import pyarrow.parquet as pq,numpy as np,cv2,random;from ourrec import Our;from common import score;from concurrent.futures import ProcessPoolExecutor
N=int(sys.argv[1]);J=[(s,m) for s in sys.argv[2].split(',') for m in sys.argv[3:]]
def f(j):
    s,m=j;T=pq.read_table(f'data/test/{s}.parquet').to_pydict();I=random.Random(1).sample(range(len(T['png'])),min(N,len(T['png'])));r=Our(m,1);return s,m,len(I),score([r(cv2.imdecode(np.frombuffer(T['png'][i],np.uint8),0))[0] for i in I],[T['text'][i] for i in I])['CER']
if __name__=='__main__':
    R={}
    with ProcessPoolExecutor(4) as e:
        for s,m,n,c in e.map(f,J):R.setdefault((s,n),[]).append(c)
    for (s,n),c in R.items():print(f'{s:14}{n:5} ',*[f'{x:6.2f}' for x in c],f'  fewer {100*(1-c[-1]/c[0]):.0f}%')
