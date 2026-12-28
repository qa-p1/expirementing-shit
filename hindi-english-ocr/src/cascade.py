"""Fast first, the big reader only where Fast is not sure. usage: cascade.py N SET,SET BIG SMALL"""
import sys;sys.path.insert(0,'src');import numpy as np,cv2,pyarrow.parquet as pq,random;from minipini import Reader;from common import score;import multiprocessing as mp
TH=[.8,.9,.95,.98,.99,.995]
def run(a):
    B=Reader(sys.argv[3],'exp/words.bin',1,sys.argv[4]);S=Reader(sys.argv[4],'exp/words.bin',1);o=[]
    for b in a:
        im=cv2.imdecode(np.frombuffer(b,np.uint8),0);t,c,W=S(im);low=min([w[3] for w in W],default=0);o.append((B(im)[0],t,low))
    return o
if __name__=='__main__':
    with mp.get_context('fork').Pool(4) as p:
        for s in sys.argv[2].split(','):
            T=pq.read_table(f'data/test/{s}.parquet').to_pydict();I=random.Random(2).sample(range(len(T['png'])),min(int(sys.argv[1]),len(T['png'])));R=p.map(run,[[T['png'][i] for i in I[j::4]] for j in range(4)]);O=[None]*len(I)
            for j in range(4):O[j::4]=R[j]
            t=[T['text'][i] for i in I];c=lambda g:score(g,t)['CER'];print(f'{s:13} big {c([o[0] for o in O]):.2f} fast {c([o[1] for o in O]):.2f} |',*[f"{h}: {c([o[1] if o[2]>=h else o[0] for o in O]):.2f} ({100*sum(o[2]<h for o in O)/len(O):.0f}%)" for h in TH],flush=True)
