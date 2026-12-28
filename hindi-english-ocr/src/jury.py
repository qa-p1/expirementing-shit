"""several readers judge each other's readings: every candidate text is scored by all of them (CTC likelihood), the best total wins. usage: jury.py N SET,SET MODEL MODEL .."""
import sys,os;sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)));import numpy as np,cv2,onnxruntime as ort
def ses(p,t=1):o=ort.SessionOptions();o.log_severity_level=4;o.intra_op_num_threads=t;return ort.InferenceSession(p,o,providers=['CPUExecutionProvider'])
def prep(im):
    if im.ndim==3:im=cv2.cvtColor(im,cv2.COLOR_BGR2GRAY)
    if im.shape[1]*48<40*im.shape[0]:n=int((56-im.shape[1]*48/im.shape[0])/2*im.shape[0]/48)+1;im=cv2.copyMakeBorder(im,0,0,n,n,cv2.BORDER_CONSTANT,value=int(np.percentile(im,85)))
    w=max(8,min(2400,round(im.shape[1]*48/im.shape[0])));im=cv2.resize(im,(w,48),interpolation=cv2.INTER_AREA if im.shape[0]>48 else cv2.INTER_CUBIC);im=cv2.copyMakeBorder(im,0,0,0,(-w)%8+8,cv2.BORDER_CONSTANT,value=127);return ((im.astype(np.float32)/255-.5)/.5)[None,None],w//4+1
def greedy(P):
    k=P.argmax(1);return tuple(int(a) for i,a in enumerate(k) if a and (i==0 or a!=k[i-1]))
def beam(L,w=6,top=8):
    """a few likely texts of one reader (prefix beam search over the likely letters)"""
    B={():(0.,-1e9)};la=np.logaddexp
    for x in L:
        c=np.argsort(-x)[:top];c=[int(a) for a in c if x[a]>-7];N={}
        for p,(b,n) in B.items():
            t=la(b,n)
            for a in c:
                if a==0:q=N.get(p,(-1e9,-1e9));N[p]=(la(q[0],t+x[0]),q[1])
                elif p and p[-1]==a:
                    q=N.get(p,(-1e9,-1e9));N[p]=(q[0],la(q[1],n+x[a]));r=p+(a,);q=N.get(r,(-1e9,-1e9));N[r]=(q[0],la(q[1],b+x[a]))
                else:r=p+(a,);q=N.get(r,(-1e9,-1e9));N[r]=(q[0],la(q[1],t+x[a]))
        B=dict(sorted(N.items(),key=lambda z:-la(*z[1]))[:w])
    return list(B)
def ctc(L,y):
    """log likelihood of text y"""
    S=2*len(y)+1;e=np.zeros(S,int);e[1::2]=y;a=np.full(S,-1e9);a[0]=L[0,0]
    if S>1:a[1]=L[0,e[1]]
    same=np.ones(S,bool);same[2:]=(e[2:]==0)|(e[2:]==e[:-2]);
    for t in range(1,len(L)):
        b=np.logaddexp(a,np.r_[-1e9,a[:-1]]);c=np.r_[-1e9,-1e9,a[:-2]] if S>1 else a;b=np.where(same,b,np.logaddexp(b,c));a=b+L[t,e]
    return np.logaddexp(a[-1],a[-2]) if S>1 else a[-1]
def judge(Ls,W=None,w=6):
    C=set()
    for L in Ls:C.add(greedy(L));C.update(beam(L,w))
    if len(C)==1:return C.pop()
    W=W or [1]*len(Ls);return max(C,key=lambda y:sum(k*ctc(L,y) for k,L in zip(W,Ls)))
if __name__=='__main__':
    import pyarrow.parquet as pq;from common import score;from concurrent.futures import ProcessPoolExecutor
    N=int(sys.argv[1]);cs=['']+list(open('exp/v2c.chars.txt',encoding='utf8').read().rstrip('\n'));tx=lambda y:''.join(cs[a] for a in y)
    def run(a):
        M=[ses(m) for m in sys.argv[3:]];o=[]
        for b in a:
            x,n=prep(cv2.imdecode(np.frombuffer(b,np.uint8),0));Ls=[np.log(np.maximum(m.run(None,{'x':x})[0][0][:n],1e-9)) for m in M];o.append([tx(greedy(L)) for L in Ls]+[tx(judge(Ls))])
        return o
    import multiprocessing as mp
    for s in sys.argv[2].split(','):
        T=pq.read_table(f'data/test/{s}.parquet').to_pydict();P=T['png'][:N];t=T['text'][:N]
        with mp.get_context('fork').Pool(4) as p:R=p.map(run,[P[i::4] for i in range(4)])
        O=[None]*len(P)
        for i in range(4):O[i::4]=R[i]
        print(s,len(t),'each',[score([o[j] for o in O],t)['CER'] for j in range(len(sys.argv)-3)],'JURY',score([o[-1] for o in O],t),flush=True)
