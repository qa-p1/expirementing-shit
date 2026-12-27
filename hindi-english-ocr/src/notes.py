"""cut real handwritten note pages into lines; first reading by the ready-made English model. usage: notes.py PROCS I"""
import sys,glob,random,json,os; sys.path.insert(0,'src'); import cv2,numpy as np; cv2.setNumThreads(1)
from ocr import Detector,crop,sess
from onnx_rec import hub
import pyarrow as pa,pyarrow.parquet as pq
n,i=int(sys.argv[1]),int(sys.argv[2]); F=sorted(f for f in glob.glob('data/raw/notes/**/*',recursive=True) if f.lower().endswith(('.jpg','.jpeg','.png'))); random.Random(4).shuffle(F); F=F[i::n]
import onnxruntime as ort
D=Detector('models/PP-OCRv6_tiny_det/inference.onnx',side=1280); R=hub('PP-OCRv6_small_rec'); P=[];T=[];C=[];S=[]
for k,f in enumerate(F):
    im=cv2.imread(f)
    if im is None: continue
    q=max(im.shape)/2600
    if q>1: im=cv2.resize(im,None,fx=1/q,fy=1/q,interpolation=cv2.INTER_AREA)
    for b in D(im):
        w,h=b[1]
        if h<18 or w<h*1.3 or w>h*32: continue
        g=cv2.cvtColor(crop(im,b),cv2.COLOR_BGR2GRAY)
        if g.std()<8: continue
        if g.shape[0]>72: g=cv2.resize(g,(max(8,int(g.shape[1]*72/g.shape[0])),72),interpolation=cv2.INTER_AREA)
        t,c=R(cv2.cvtColor(g,cv2.COLOR_GRAY2BGR))[:2]
        if c<.35 or not t.strip(): continue
        P.append(cv2.imencode('.jpg',g,[1,92])[1].tobytes()); T.append(t); C.append(float(c)); S.append(os.path.relpath(f,'data/raw/notes'))
    if k%50==0: print(k,len(F),len(P),flush=True)
os.makedirs('data/notes',exist_ok=True); pq.write_table(pa.table(dict(png=P,text=T,conf=C,src=S)),f'data/notes/{i}.parquet'); print('DONE',len(P),flush=True)
