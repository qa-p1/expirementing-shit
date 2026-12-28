"""real notebook handwriting in the Hindi script (Nepali pages). One-line pieces are used whole, longer ones are cut into lines and lined up with their text. Answers are partly machine made: a line stays only when the reading supports it.
usage: nep.py PART PARTS      last 1,300 pieces are kept apart for watching (data/hold6/xnep)"""
import sys,glob,re;sys.path.insert(0,'src');import cv2,numpy as np,pyarrow.parquet as pq;from minipini import *;from shard import Writer,pad;from common import norm;from rapidfuzz.distance import Levenshtein as L
a,p=int(sys.argv[1]),int(sys.argv[2]);CS=set(open('data/charset.txt',encoding='utf8').read().rstrip('\n'));M=MiniPini('exp/s3_int8.onnx',threads=1);W={k:Writer(f'data/hold6/{k}_{a}') for k in('nep','xnep')};c=dict(one=0,one_ok=0,many=0,lines=0,lines_ok=0,other=0);n=0
F=sorted(glob.glob('data/raw/nep/**/*.parquet',recursive=True));tot=sum(pq.ParquetFile(f).metadata.num_rows for f in F);strip=lambda s:re.sub(r'[\s।.,\-]','',s)
def good(h,t): d=L.normalized_distance(strip(h),strip(t)); return d<=(.5 if len(strip(t))>5 else .34)
for f in F:
    for b in pq.ParquetFile(f).iter_batches(64):
        for q in b.to_pylist():
            n+=1
            if n%p!=a: continue
            t=re.sub('[\u200b-\u200f\ufeff]','',q['text'] or '').replace('\xa0',' ');T=[re.sub(r' (?=[।,.;:?!)])','',' '.join(norm(x).split())) for x in t.split('\n')];T=[x for x in T if x];w=W['xnep' if n>tot-1300 else 'nep']
            if not T: continue
            im=cv2.imdecode(np.frombuffer(q['image']['bytes'],np.uint8),1)
            if im is None or min(im.shape[:2])<12: continue
            if len(T)==1 and im.shape[0]<1.2*im.shape[1]:
                c['one']+=1;x=T[0];h=M.read(pad(cv2.cvtColor(im,cv2.COLOR_BGR2GRAY)))[0]
                if set(x)<=CS and good(h,x): w.add(im,x,'note_hi');c['one_ok']+=1
                continue
            c['many']+=1
            try: r=M.scan(im)
            except Exception: c['other']+=1;continue
            used=set()
            for R in group_rows(r['segs']):                                     # each written line, or one piece of it, against the lines of the answer
                for g in R:
                    c['lines']+=1;B=min(((L.normalized_distance(strip(g.text),strip(x)),i) for i,x in enumerate(T) if i not in used),default=(9,0))
                    if B[0]<9 and set(T[B[1]])<=CS and good(g.text,T[B[1]]): used.add(B[1]);w.add(crop(r['image'],g.box),T[B[1]],'note_hi');c['lines_ok']+=1
            if c['many']%200==0: print(a,n,c,flush=True)
print('DONE',a,c,{k:v.close() for k,v in W.items()},flush=True)
