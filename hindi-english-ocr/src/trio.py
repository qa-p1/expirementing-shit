"""is a third reader (trained on stretched lines) worth it? usage: trio.py BIG SMALL WIDE N SET,.. [stretch]"""
import sys,re;sys.path.insert(0,'src');import cv2,numpy as np,pyarrow.parquet as pq,random;import minipini as o;from minipini import Reader,likely,ink,fixdate,sess;from common import score;import multiprocessing as mp
K=float(sys.argv[6]) if len(sys.argv)>6 else 1.5
def strip(im):
    if im.shape[1]*48<40*im.shape[0]:n=int((56-im.shape[1]*48/im.shape[0])/2*im.shape[0]/48)+1;im=cv2.copyMakeBorder(im,0,0,n,n,cv2.BORDER_CONSTANT,value=int(np.percentile(im,85)))
    w=max(8,min(2400,round(im.shape[1]*48/im.shape[0])));return ink(cv2.resize(im,(w,48),interpolation=cv2.INTER_AREA if im.shape[0]>48 else cv2.INTER_CUBIC))
def odds(s,m):w=m.shape[1];m=cv2.copyMakeBorder(m,0,0,0,(-w)%8+8,cv2.BORDER_CONSTANT,value=127);return s.run(None,{'x':((m.astype(np.float32)/255-.5)/.5)[None,None]})[0][0][:w//4+1].astype(np.float64)
G=[(b,s) for b in(0,.5,1.) for s in(0,.35,.7)]+[(9,0),(9,.7)]
def run(a):
    R=Reader(sys.argv[1],'exp/words.bin',1,partner=sys.argv[2]);X=sess(sys.argv[3],1);O=[]
    for b in a:
        im=cv2.imdecode(np.frombuffer(b,np.uint8),0);m=strip(im);Q=odds(R.p,m);g2,t2,_,q2=R.decode(Q)
        if q2 and min(q2)>=o.SURE and all(R.lex.word(z)>=R.lex.oov for z in t2.split()):O.append([t2]*len(G));continue
        P=odds(R.s,m);W=odds(X,cv2.resize(m,(max(8,int(m.shape[1]*K)),48),interpolation=cv2.INTER_LINEAR));C={};r=[]
        D=[R.decode(z) for z in(P,W,Q)];hi=re.search('[\u0900-\u097f]',D[0][0]);L=[np.log(np.maximum(z,1e-6)) for z in(P,W,Q)];S={}
        for g,t,_,_ in D:
            for c in(t,g):
                if c.strip() and c not in S:S[c]=[likely(l,[R.i[x] for x in c]) for l in L]+[sum(R.lex.word(z) for z in c.split())]
        for be,sm in G:
            sm=sm*(.36 if hi else 1);p1=0 if be==9 else 1;be=1 if be==9 else be;use=[k for k,f in((0,p1),(1,be),(2,sm)) if f]
            c=[x for x in S if any(x in(D[k][0],D[k][1]) for k in use)]
            if not c:r.append('');continue
            t=max(c,key=lambda x:p1*S[x][0]+be*S[x][1]+sm*S[x][2]+(p1+be+sm)*.2*S[x][3]);j=use[0];cf=D[j][3];wd=D[j][0].split();T=t.split()
            if len(T)==len(wd) and cf:
                i=0;conf=[]
                for m_ in re.finditer(r'\S+',D[j][0]):conf.append(min(cf[m_.start():m_.end()]))
                if len(use)==1:t=R.mend(T,conf,[(P,W,Q)[j]])
                else:t=R.mend(T,conf,[(P,W,Q)[k] for k in use[:2]]) if len(use)==2 else R.mend(T,conf,[P,Q])
            r.append(fixdate(' '.join(t.split())))
        O.append(r)
    return O
if __name__=='__main__':
    print('(weight of the stretched reader, weight of Fast); 9 = stretched instead of the big one');print(' '*13,*[f'{b},{s}' for b,s in G],sep='  ');A=np.zeros(len(G));n=0
    with mp.get_context('fork').Pool(4) as p:
        for s in sys.argv[5].split(','):
            T=pq.read_table(f'data/test/{s}.parquet').to_pydict();I=random.Random(2).sample(range(len(T['png'])),min(int(sys.argv[4]),len(T['png'])));O_=[None]*len(I)
            for j,r in enumerate(p.map(run,[[T['png'][i] for i in I[j::4]] for j in range(4)])):O_[j::4]=r
            z=[score([x[k] for x in O_],[T['text'][i] for i in I])['CER'] for k in range(len(G))];A+=np.array(z)/max(z[2],.1);n+=1;print(f'{s:13}',*[f'{x:5.2f}' for x in z],flush=True)
    print('against Max + Fast now',*[f'{x/n:.3f}' for x in A])
