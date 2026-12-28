"""unknown words that were read unsurely: the nearest words of the word list are proposed, and the readers' own odds decide. usage: near.py BIG SMALL N SET,.."""
import sys,re;sys.path.insert(0,'src');import cv2,numpy as np,pyarrow.parquet as pq,random,collections;import minipini as o;from minipini import Reader,likely;from common import score;import multiprocessing as mp;from rapidfuzz.distance import Levenshtein as Lv;from rapidfuzz import process
import os;CF=float(os.environ.get("CF",.9));EDGE='।,.-:;()"\'!?/|*'
def run(a):
    R=Reader(sys.argv[1],'exp/words.bin',1,partner=sys.argv[2]);D=collections.defaultdict(list);[D[(len(w),'\u0900'<=w[0]<='\u097f')].append(w) for w in R.lex.d if len(w)>=3];O=[]
    keep={}
    old=o.likely
    for b in a:
        im=cv2.imdecode(np.frombuffer(b,np.uint8),0);t,c,W=R(im);r=[t]*len(V);words=t.split();E=getattr(R,'last',None)
        if E and len(words)==len(W):
            P,Q=E;k=.25 if re.search('[\u0900-\u097f]',t) else .7;LP=[np.log(np.maximum(z,1e-6)) for z in (P,Q)];ll=lambda s:likely(LP[0],[R.i[x] for x in s])+k*likely(LP[1],[R.i[x] for x in s]);base=ll(t);cur=[list(words) for _ in V];got=[base]*len(V)
            for i,w in enumerate(words):
                core=w.strip(EDGE)
                if len(core)<4 or not re.fullmatch(r"[A-Za-z']+|[\u0900-\u0963\u0970-\u097f]+",core) or R.lex.word(w)>=R.lex.oov or W[i][3]>CF:continue
                hi='\u0900'<=core[0]<='\u097f';low=core.lower();far=1 if len(core)<6 else 2;C=[]
                for n in range(len(core)-far,len(core)+far+1):C+=[x for x,_,_ in process.extract(low,D[(n,hi)],scorer=Lv.distance,score_cutoff=far,limit=12)]
                best=[]
                for x in C:
                    y=x if hi else (x.upper() if core.isupper() else x[0].upper()+x[1:] if core[0].isupper() else x);z=w.replace(core,y,1);s=' '.join(words[:i]+[z]+words[i+1:]);best.append((ll(s)-base,R.lex.d[x],z,Lv.distance(low,x)))
                for v,(lam,cost) in enumerate(V):
                    q=[(d+lam*(p-R.lex.word(w))*(1+k)-cost,z) for d,p,z,e in best]
                    if q and max(q)[0]>0:cur[v][i]=max(q)[1]
            r=[' '.join(x) for x in cur]
        O.append([t]+r)
    return O
V=[(1.,3),(1.,1),(1.5,3),(1.5,5),(2.5,5),(2.5,8)]
if __name__=='__main__':
    print('now | pull, extra cost:',V)
    with mp.get_context('fork').Pool(4) as p:
        for s in sys.argv[4].split(','):
            T=pq.read_table(f'data/test/{s}.parquet').to_pydict();I=random.Random(2).sample(range(len(T['png'])),min(int(sys.argv[3]),len(T['png'])));O=[None]*len(I)
            for j,r in enumerate(p.map(run,[[T['png'][i] for i in I[j::4]] for j in range(4)])):O[j::4]=r
            t=[T['text'][i] for i in I];print(f'{s:13}',*[f"{score([x[k] for x in O],t)['CER']:.2f}" for k in range(len(V)+1)],flush=True)
            if s=='hand_en_wild':print([(x[0][:30],x[4][:30],y[:30]) for x,y in zip(O,t) if x[4]!=x[0]][:14])
