"""line finder settings on whole photos. usage: tunedet.py READER FROM TO 'setting' ...   setting = python assignments on the detector d and the module o"""
import sys,os,re,json,collections;sys.path.insert(0,'src');import cv2,numpy as np,pyarrow.parquet as pq,random;import multiprocessing as mp;import minipini as o,ocr
from minipini import MiniPini
W=lambda t:[w for w in re.sub(r'[^\w\s]',' ',t.lower()).split()]
def run(a):
    M={};o=[]
    for b,ann,f in a:
        im=cv2.imdecode(np.frombuffer(b,np.uint8),1);T=collections.Counter(w for x in json.loads(ann) if not x['text'].startswith('%') for w in W(x['text']));q=[sum(T.values())]
        for s in sys.argv[4:]:
            if s not in M:
                e={};exec(s,{},e);M[s]=MiniPini(sys.argv[1],threads=1,partner=os.environ.get('PARTNER') or None,det=f"models/PP-OCRv6_{e.pop('det','tiny')}_det/inference.onnx",side=e.pop('side',1280));[setattr(M[s].det,k,v) for k,v in e.items()]
            G=collections.Counter(W(' '.join(M[s].scan(im)['lines'])));q+=[sum((T&G).values()),sum(G.values())]
        o.append(q)
    return o
if __name__=='__main__':
    t=pq.read_table('data/raw/gnhk_test.parquet',columns=['image','annotations','filename']).to_pydict();I=random.Random(5).sample(range(172),172)[int(sys.argv[2]):int(sys.argv[3])];J=[(t['image'][i]['bytes'],t['annotations'][i],t['filename'][i]) for i in I]
    with mp.get_context('fork').Pool(4) as p:R=np.array([x for y in p.map(run,[J[j::4] for j in range(4)]) for x in y]).sum(0)
    for k,s in enumerate(sys.argv[4:]):r,g=R[1+2*k]/R[0],R[1+2*k]/R[2+2*k];print(f'{s:40} found {100*r:.1f} right {100*g:.1f}  F {200*r*g/(r+g):.2f}')
