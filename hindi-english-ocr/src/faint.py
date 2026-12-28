"""does darkening faint writing before reading help? usage: faint.py BIG SMALL N SET,.."""
import sys;sys.path.insert(0,'src');import cv2,numpy as np,pyarrow.parquet as pq,random;from minipini import Reader;from common import score;import multiprocessing as mp
def con(m): a,b=np.percentile(m,(1,70));return b-a
def boost(m,to):
    a,b=np.percentile(m,(1,70)); g=(m.astype(np.float32)-b)*(to/max(b-a,8))+max(b,200); return np.clip(g,0,255).astype(np.uint8)
def run(a):
    R=Reader(sys.argv[1],'exp/words.bin',1,partner=sys.argv[2]);o=[]
    for b in a:
        m=cv2.imdecode(np.frombuffer(b,np.uint8),0);c=con(m);p,cp,w=R(m);lp=min([x[3] for x in w],default=0);r=[c,p]
        if c<80 and np.median(m)>90:
            q,cq,w=R(boost(m,130));lq=min([x[3] for x in w],default=0);r+=[q,q if cq>cp else p,q if cq>cp+.03 else p,q if len(q)>=len(p) and cq>cp-.05 or cq>cp+.05 else p]
        else:r+=[p]*4
        o.append(r)
    return o
if __name__=='__main__':
    with mp.get_context('fork').Pool(4) as p:
        for s in sys.argv[4].split(','):
            T=pq.read_table(f'data/test/{s}.parquet').to_pydict();I=random.Random(12).sample(range(len(T['png'])),min(int(sys.argv[3]),len(T['png'])));O=[None]*len(I)
            for j,r in enumerate(p.map(run,[[T['png'][i] for i in I[j::4]] for j in range(4)])):O[j::4]=r
            t=[T['text'][i] for i in I];print(f'{s:13} plain, boosted, surer, clearly surer, longer:',*[f"{score([o[k] for o in O],t)['CER']:.2f}" for k in range(1,6)],flush=True)
            if s=='hx_real':[print(o[0],'|',x,'|',o[1],'|',o[2]) for o,x in zip(O,t) if o[1]!=o[2]]
