"""how trustworthy is a line when two different models read it the same? checked on labelled test lines"""
import sys;sys.path.insert(0,'src');from common import *;from ourrec import Our;from onnx_rec import hub;import re,cv2,numpy as np,pyarrow.parquet as pq
from rapidfuzz.distance import Levenshtein as L
t=pq.read_table('data/test/hand_en_wild.parquet').to_pydict();N=450;A=Our('exp/s1b.onnx');B=hub('PP-OCRv6_small_rec');sq=lambda s:re.sub(r'\s','',norm(s))
R=[]
for b,g in list(zip(t['png'],t['text']))[:N]: im=cv2.imdecode(np.frombuffer(b,np.uint8),1); a,ca=A(im); v,cv=B(im)[:2]; R.append((norm(a),ca,norm(v),cv,norm(g)))
def rep(n,k,f):
    if k: e=sum(L.distance(sq(f(r)),sq(r[4])) for r in k); print(f'{n}: {100*len(k)/len(R):.0f}% kept, {100*e/sum(len(sq(r[4])) for r in k):.2f}% letters wrong, mean len {np.mean([len(r[4]) for r in k]):.0f}')
rep('ours all',R,lambda r:r[0]);rep('v6 all',R,lambda r:r[2])
for d in(0,.05,.1,.2,.3):
    k=[r for r in R if len(sq(r[0]))>=3 and L.normalized_distance(sq(r[0]),sq(r[2]))<=d]; rep(f'agree<={d} use ours',k,lambda r:r[0]); rep(f'agree<={d} use v6',k,lambda r:r[2]); rep(f'agree<={d} more confident one',k,lambda r:r[0] if r[1]>r[3] else r[2])
print()
for r in [r for r in R if sq(r[0])==sq(r[2])!=sq(r[4])][:30]: print('read:',r[0],' | label:',r[4])
