"""our best reader looks at every label that no machine reading supports yet (Hindi words and all '?')"""
import sys,json;sys.path.insert(0,'src');import cv2,numpy as np;from multiprocessing import Pool;from labelscore import *
def init():
    global R;cv2.setNumThreads(1);from minipini import Reader;R=Reader('exp/n_best.onnx','exp/words.bin',1,partner='exp/n_fast.onnx')
def one(p):
    with open(P+'pack/'+p[0],'rb') as h:h.seek(p[1]);return R(cv2.imdecode(np.frombuffer(h.read(p[2]),np.uint8),0))[0]
if __name__=='__main__':
    a,p=int(sys.argv[1]),int(sys.argv[2]);X=[x for x in load() if not x['known'] and x['mark']!='x' and nz(x['text']) and nz(x['text']) not in {nz(h) for h in x['hints']} and (x['mark']=='?' or x['kind']=='hindi')];X=X[a::p]
    with Pool(4,init) as q:M=q.map(one,[S[x['s']-1][1][x['n']-1] for x in X],16)
    json.dump({f"{x['s']}.{x['n']}":m for x,m in zip(X,M)},open(f'data/office/judge_{a}.json','w'),ensure_ascii=False);print(len(X),'judged, agree',sum(nz(x['text'])==nz(m) for x,m in zip(X,M)))
