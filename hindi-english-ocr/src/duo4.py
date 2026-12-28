"""how hard should the word list pull? usage: duo4.py N SET,SET BIG SMALL"""
import sys;sys.path.insert(0,'src');import numpy as np,cv2,pyarrow.parquet as pq,random;from jury import ses,prep,greedy,ctc;from lexdec import Lex;from minipini import fixdate;from common import score;import multiprocessing as mp
cs=['']+list(open('exp/v2c.chars.txt',encoding='utf8').read().rstrip('\n'));ix={c:i for i,c in enumerate(cs)};AL=[.2,.35,.5]
def run(a):
    M=[ses(p) for p in sys.argv[3:5]];X=[Lex('exp/words.bin',l) for l in AL];o=[]
    for b in a:
        x,n=prep(cv2.imdecode(np.frombuffer(b,np.uint8),0));P=[m.run(None,{'x':x})[0][0][:n].astype(np.float64) for m in M];L=[np.log(np.maximum(p,1e-6)) for p in P];gr=[''.join(cs[c] for c in greedy(p)) for p in P];r=[]
        sure=[min([1]+[p[i].max() for i in range(len(p)) if p[i].argmax()]) for p in P];w=.25 if any('\u0900'<=c<='\u097f' for c in gr[0]) else .7
        for l,X_ in zip(AL,X):
            T=[X_(p,cs) if q<.97 else g for p,g,q in zip(P,gr,sure)];C=list(dict.fromkeys(T+gr))
            S={y:ctc(L[0],[ix[c] for c in y])+w*ctc(L[1],[ix[c] for c in y]) for y in C} if len(C)>1 else {C[0]:0};pr={y:sum(X_.word(z) for z in y.split()) for y in C};r.append(max(C,key=lambda y:S[y]+(1+w)*l*pr[y]))
        o.append([fixdate(' '.join(t.split())) for t in r])
    return o
if __name__=='__main__':
    with mp.get_context('fork').Pool(4) as p:
        for s in sys.argv[2].split(','):
            T=pq.read_table(f'data/test/{s}.parquet').to_pydict();I=random.Random(2).sample(range(len(T['png'])),min(int(sys.argv[1]),len(T['png'])));R=p.map(run,[[T['png'][i] for i in I[j::4]] for j in range(4)]);O=[None]*len(I)
            for j in range(4):O[j::4]=R[j]
            t=[T['text'][i] for i in I];print(f'{s:14}',*[f"{l}: {score([o[k] for o in O],t)['CER']:.2f}" for k,l in enumerate(AL)],flush=True)
