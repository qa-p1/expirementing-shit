"""read each line several times, slightly changed but with every letter in the same place, and average. usage: looks.py ONNX N SET .."""
import sys;sys.path.insert(0,'src');import numpy as np,cv2,pyarrow.parquet as pq,random;from jury import ses,prep,greedy;from common import score;import multiprocessing as mp
K3=cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(2,2))
def views(g):
    h,w=g.shape;bg=int(np.percentile(g,85));sh=lambda dy:cv2.warpAffine(g,np.float32([[1,0,0],[0,1,dy*h/48]]),(w,h),borderValue=bg);z=lambda f:cv2.warpAffine(g,np.float32([[1,0,0],[0,f,(1-f)*h/2]]),(w,h),borderValue=bg,flags=cv2.INTER_AREA)
    lo,hi=np.percentile(g,(1,90));con=np.clip((g.astype(np.float32)-lo)*(215./max(20,hi-lo))+20,0,255).astype(np.uint8);sl=lambda a:cv2.warpAffine(g,np.float32([[1,a,-a*h/2],[0,1,0]]),(w,h),borderValue=bg);bl=cv2.GaussianBlur(g,(0,0),max(.4,h/90))
    return dict(o=g,up=sh(-2.5),dn=sh(2.5),small=z(.86),big=z(1.1),con=con,sl=sl(.12),sr=sl(-.12),bl=bl)
SETS=dict(one=['o'],updn=['o','up','dn'],size=['o','small','big'],con=['o','con'],slant=['o','sl','sr'],mix5=['o','small','con','sl','sr'],all=['o','up','dn','small','big','con','sl','sr','bl'])
def run(a):
    m=ses(sys.argv[1]);o=[]
    for b in a:
        L={k:None for k in()}
        for k,v in views(cv2.imdecode(np.frombuffer(b,np.uint8),0)).items():x,n=prep(v);L[k]=np.log(np.maximum(m.run(None,{'x':x})[0][0][:n],1e-7))
        o.append({s:''.join(cs[c] for c in greedy(np.mean([L[k] for k in q],0))) for s,q in SETS.items()})
    return o
cs=['']+list(open('exp/v2c.chars.txt',encoding='utf8').read().rstrip('\n'))
if __name__=='__main__':
    N=int(sys.argv[2])
    with mp.get_context('fork').Pool(4) as p:
        for s in sys.argv[3:]:
            T=pq.read_table(f'data/test/{s}.parquet').to_pydict();I=random.Random(1).sample(range(len(T['png'])),min(N,len(T['png'])));R=p.map(run,[[T['png'][i] for i in I[j::4]] for j in range(4)]);O=[None]*len(I)
            for j in range(4):O[j::4]=R[j]
            t=[T['text'][i] for i in I];print(f'{s:14}',*[f"{k} {score([o[k] for o in O],t)['CER']:.2f}" for k in SETS],flush=True)
