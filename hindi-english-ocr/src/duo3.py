"""the pair inside the real pipeline (word list included). usage: duo3.py N SET,SET BIG SMALL"""
import sys;sys.path.insert(0,'src');import numpy as np,cv2,pyarrow.parquet as pq,random;from jury import ses,prep,greedy,ctc;from lexdec import Lex;from minipini import fixdate;from common import score;import multiprocessing as mp
cs=['']+list(open('exp/v2c.chars.txt',encoding='utf8').read().rstrip('\n'));ix={c:i for i,c in enumerate(cs)};W=[0,.3,.5,.7,1.]
def run(a):
    M=[ses(p) for p in sys.argv[3:5]];X=Lex('exp/words.bin',.2);o=[]
    for b in a:
        x,n=prep(cv2.imdecode(np.frombuffer(b,np.uint8),0));P=[m.run(None,{'x':x})[0][0][:n].astype(np.float64) for m in M];L=[np.log(np.maximum(p,1e-6)) for p in P];gr=[''.join(cs[c] for c in greedy(p)) for p in P]
        def lx(p,g):
            k=p.argmax(1);q=[p[i,k[i]] for i in range(len(k)) if k[i] and (i==0 or k[i]!=k[i-1])]
            return X(p,cs) if q and min(q)<.97 else g
        T=[lx(p,g) for p,g in zip(P,gr)];f=lambda t:fixdate(' '.join(t.split()))
        if T[0]==T[1]:o.append([f(T[0])]*(len(W)+1));continue
        C=list(dict.fromkeys(T+gr));S=[(ctc(L[0],[ix[c] for c in y]),ctc(L[1],[ix[c] for c in y]),.2*sum(X.word(w) for w in y.split())) for y in C]
        o.append([f(T[0])]+[f(C[max(range(len(C)),key=lambda i:S[i][0]+w*S[i][1]+(1+w)*S[i][2])]) for w in W])
    return o
if __name__=='__main__':
    with mp.get_context('fork').Pool(4) as p:
        for s in sys.argv[2].split(','):
            T=pq.read_table(f'data/test/{s}.parquet').to_pydict();I=random.Random(1).sample(range(len(T['png'])),min(int(sys.argv[1]),len(T['png'])));R=p.map(run,[[T['png'][i] for i in I[j::4]] for j in range(4)]);O=[None]*len(I)
            for j in range(4):O[j::4]=R[j]
            t=[T['text'][i] for i in I];c=[score([o[k] for o in O],t)['CER'] for k in range(len(W)+1)];print(f'{s:14} app now {c[0]:.2f} | pair:',*[f'{w}:{x:.2f}' for w,x in zip(W,c[1:])],flush=True)
