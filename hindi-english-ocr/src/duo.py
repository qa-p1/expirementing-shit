"""two different readers averaged moment by moment. usage: duo.py N SET,SET BIG SMALL"""
import sys;sys.path.insert(0,'src');import numpy as np,cv2,pyarrow.parquet as pq,random;from jury import ses,prep,greedy;from common import score;import multiprocessing as mp
cs=['']+list(open('exp/v2c.chars.txt',encoding='utf8').read().rstrip('\n'));W=[0,.2,.35,.5,1]
def run(a):
    M=[ses(p) for p in sys.argv[3:5]];o=[]
    for b in a:
        x,n=prep(cv2.imdecode(np.frombuffer(b,np.uint8),0));P=[np.log(np.maximum(m.run(None,{'x':x})[0][0][:n],1e-6)) for m in M];t=lambda q:''.join(cs[c] for c in greedy(q));o.append([t((1-w)*P[0]+w*P[1]) for w in W])
    return o
if __name__=='__main__':
    with mp.get_context('fork').Pool(4) as p:
        for s in sys.argv[2].split(','):
            T=pq.read_table(f'data/test/{s}.parquet').to_pydict();I=random.Random(1).sample(range(len(T['png'])),min(int(sys.argv[1]),len(T['png'])));R=p.map(run,[[T['png'][i] for i in I[j::4]] for j in range(4)]);O=[None]*len(I)
            for j in range(4):O[j::4]=R[j]
            t=[T['text'][i] for i in I];print(f'{s:14}',*[f"small x{w}: {score([o[k] for o in O],t)['CER']:.2f}" for k,w in enumerate(W)],flush=True)
