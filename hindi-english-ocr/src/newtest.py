"""letters wrong on the four new-writer tests. usage: newtest.py MODEL.onnx [PARTNER.onnx]"""
import sys;sys.path.insert(0,'src');import cv2,numpy as np,pyarrow.parquet as pq,re;from multiprocessing import Pool;import rapidfuzz.distance.Levenshtein as L
def init(a):
    global R;cv2.setNumThreads(1);from minipini import Reader;R=Reader(a[0],'exp/words.bin',1,partner=a[1] if len(a)>1 else None)
def one(b):return R(cv2.imdecode(np.frombuffer(b,np.uint8),0))[0]
if __name__=='__main__':
    nz=lambda s:re.sub(r'\s+','',s.lower());pl=lambda s:re.sub(r'[\W_]','',s.lower());o=[]
    with Pool(4,init,(sys.argv[1:],)) as p:
        for s in('office','photo','hindi','line_hi'):
            t=pq.read_table(f'data/test/nw_{s}.parquet').to_pydict();G=p.map(one,t['png'],8);e=lambda f:100*sum(L.distance(f(a),f(b)) for a,b in zip(t['text'],G))/sum(len(f(a)) for a in t['text']);o.append(f"{s} {e(nz):.1f} (letters and digits only {e(pl):.1f}; lines right {100*sum(pl(a)==pl(b) for a,b in zip(t['text'],G))/len(G):.0f}%)")
    print(sys.argv[1],' | '.join(o))
