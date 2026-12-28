"""letters wrong and exact on the line version of the hard exam. usage: hx.py ONNX [N]"""
import sys;sys.path.insert(0,'src');import cv2,numpy as np,pyarrow.parquet as pq,glob,re;from minipini import Reader;from shard import pad;from rapidfuzz.distance import Levenshtein as L;from common import norm
R=Reader(sys.argv[1],None,1);N=int(sys.argv[2]) if len(sys.argv)>2 else 10**6;o=[]
for f in sorted(glob.glob('data/test/hx_*.parquet')):
    t=pq.read_table(f).to_pydict();G=[norm(x).strip() for x in t['text'][:N]];H=[norm(R(pad(cv2.imdecode(np.frombuffer(b,np.uint8),0)))[0]).strip() for b in t['png'][:N]];o.append(f"{f.split('hx_')[1][:-8]} {100*sum(L.distance(a,b) for a,b in zip(H,G))/sum(map(len,G)):.1f}/{100*sum(a==b for a,b in zip(H,G))/len(G):.0f}")
    if len(sys.argv)>3: [print('   ',repr(a),'| true',repr(b)) for a,b in list((a,b) for a,b in zip(H,G) if a!=b)[:int(sys.argv[3])]]
print(sys.argv[1].split('/')[-1],' | '.join(o),flush=True)
