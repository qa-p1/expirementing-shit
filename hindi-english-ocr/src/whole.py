"""whole photos: how many written words come out right, whatever the order. usage: [DET= SIDE= PARTNER=] whole.py BIG N [offset]"""
import sys,os,re,json,collections;sys.path.insert(0,'src');import cv2,numpy as np,pyarrow.parquet as pq,random;import multiprocessing as mp
from minipini import MiniPini
W=lambda t:[w for w in re.sub(r'[^\w\s]',' ',t.lower()).split()]
def run(a):
    M=MiniPini(sys.argv[1],threads=1,partner=os.environ.get('PARTNER') or None,det=os.environ.get('DET','models/PP-OCRv6_tiny_det/inference.onnx'),side=int(os.environ.get('SIDE',1280)));o=[]
    for b,ann,f in a:
        T=[w for x in json.loads(ann) if not x['text'].startswith('%') for w in W(x['text'])];r=M.scan(cv2.imdecode(np.frombuffer(b,np.uint8),1));G=W(' '.join(r['lines']));c=collections.Counter(T)&collections.Counter(G);o.append((sum(c.values()),len(T),len(G),f,r['photo'].get('turned',0)))
    return o
if __name__=='__main__':
    t=pq.read_table('data/raw/gnhk_test.parquet',columns=['image','annotations','filename']).to_pydict();I=random.Random(5).sample(range(172),int(sys.argv[2]));J=[(t['image'][i]['bytes'],t['annotations'][i],t['filename'][i]) for i in I]
    with mp.get_context('fork').Pool(4) as p:R=[x for y in p.map(run,[J[j::4] for j in range(4)]) for x in y]
    s=lambda k:sum(r[k] for r in R);print(sys.argv[1],os.environ.get('DET','tiny')[-30:],os.environ.get('SIDE',''),len(R),f'photos: found {100*s(0)/s(1):.1f}% of {s(1)} words, {100*s(0)/s(2):.1f}% of what it wrote is right');print('worst',[(r[3],f'{r[0]}/{r[1]}',r[4]) for r in sorted(R,key=lambda r:(r[0]-r[1])*1.)[:8]])
