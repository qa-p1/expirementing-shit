"""two readers propose texts, both score every proposal; the best weighted sum wins. usage: duo2.py N SET,SET BIG SMALL"""
import sys;sys.path.insert(0,'src');import numpy as np,cv2,pyarrow.parquet as pq,random;from jury import *;from common import score;import multiprocessing as mp
cs=['']+list(open('exp/v2c.chars.txt',encoding='utf8').read().rstrip('\n'));W=[0,.25,.4,.6,.8,1.]
def run(a):
    M=[ses(p) for p in sys.argv[3:5]];o=[]
    for b in a:
        x,n=prep(cv2.imdecode(np.frombuffer(b,np.uint8),0));P=[np.log(np.maximum(m.run(None,{'x':x})[0][0][:n],1e-6)) for m in M];t=lambda q:''.join(cs[c] for c in q);A=[greedy(q) for q in P];mix=[greedy((1-w)*P[0]+w*P[1]) for w in(.2,.35)];C=list(dict.fromkeys(A+mix))
        if len(set(A))==1:o.append([t(A[0])]*(2*len(W)+1));continue
        D=list(dict.fromkeys(C+beam(P[0],5)+beam(P[1],5)));S=[[ctc(q,y) for q in P] for y in D];nc=len(C)
        o.append([t(D[max(range(k),key=lambda i:S[i][0]+w*S[i][1])]) for k in(nc,len(D)) for w in W]+[t(mix[0])])
    return o
if __name__=='__main__':
    with mp.get_context('fork').Pool(4) as p:
        for s in sys.argv[2].split(','):
            T=pq.read_table(f'data/test/{s}.parquet').to_pydict();I=random.Random(1).sample(range(len(T['png'])),min(int(sys.argv[1]),len(T['png'])));R=p.map(run,[[T['png'][i] for i in I[j::4]] for j in range(4)]);O=[None]*len(I)
            for j in range(4):O[j::4]=R[j]
            t=[T['text'][i] for i in I];c=[score([o[k] for o in O],t)['CER'] for k in range(2*len(W)+1)];print(f'{s:14} few:',*[f'{w}:{x:.2f}' for w,x in zip(W,c)],'| beam:',*[f'{w}:{x:.2f}' for w,x in zip(W,c[len(W):])],f'| avg.2 {c[-1]:.2f}',flush=True)
