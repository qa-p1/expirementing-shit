"""FUNSD+ office forms: word boxes -> lines of neighbouring words"""
import sys,glob;sys.path.insert(0,'src');import cv2,numpy as np,pyarrow.parquet as pq;from shard import Writer;from common import norm;cv2.setNumThreads(1)
CS=set(open('data/charset.txt',encoding='utf8').read().rstrip('\n'));W=Writer('data/hold6/forms_0');n=0
for f in sorted(glob.glob('data/raw/funsd/**/*.parquet',recursive=True)):
    P=pq.ParquetFile(f);bk=[c for c in P.schema_arrow.names if 'box' in c.lower()][0]
    for b in P.iter_batches(16):
        for q in b.to_pylist():
            im=cv2.imdecode(np.frombuffer(q['image']['bytes'],np.uint8),0);H,Wd=im.shape;B=[list(map(float,x)) for x in q[bk]];k=(Wd/1000,H/1000) if max(max(x) for x in B)<=1000 and max(H,Wd)>1050 else (1,1);R=[]
            for t,x in zip(q['words'],B):
                x=[x[0]*k[0],x[1]*k[1],x[2]*k[0],x[3]*k[1]];h=x[3]-x[1]
                if h<6 or x[2]-x[0]<3 or not t.strip(): continue
                g=R[-1] if R else None
                if g and abs((g[1]+g[3])/2-(x[1]+x[3])/2)<.35*h and -.3*h<x[0]-g[2]<.9*h and .6<h/(g[3]-g[1])<1.6: g[1]=min(g[1],x[1]);g[2]=x[2];g[3]=max(g[3],x[3]);g[4]+=' '+t
                else: R.append(x+[t])
            for x0,y0,x1,y1,t in R:
                t=' '.join(norm(t).split());p=(y1-y0)*.1;c=im[int(max(0,y0-p)):int(y1+p)+1,int(max(0,x0-p)):int(x1+p)+1]
                if t and set(t)<=CS and min(c.shape)>7 and c.shape[1]/c.shape[0]>.25*len(t)*.8: W.add(c,t,'real_print');n+=1
print(n,W.close())
