"""all lines of pages without answers, with the readings of both our readers. usage: pagecut.py hi|en PART PARTS"""
import sys,zipfile,os;sys.path.insert(0,'src');import cv2,numpy as np,pyarrow as pa,pyarrow.parquet as pq;from minipini import *
s,a,p=sys.argv[1],int(sys.argv[2]),int(sys.argv[3]);cv2.setNumThreads(1);z=zipfile.ZipFile(f'data/raw/iiit/p24_{s}_test.zip');T=sorted(x for x in z.namelist() if x.lower().endswith('jpg'))[a::p];M=MiniPini('exp/n_fast.onnx',threads=1);B=Reader('exp/n_best.onnx','exp/words.bin',1,partner='exp/n_fast.onnx');R=dict(png=[],page=[],fast=[],mini=[],conf=[]);out=f'data/lines/pg_{s}_{a}.parquet'
for i,f in enumerate(T):
    im=cv2.imdecode(np.frombuffer(z.read(f),np.uint8),1)
    if im is None:continue
    k=2200/max(im.shape[:2])
    if k<1:im=cv2.resize(im,None,fx=k,fy=k,interpolation=cv2.INTER_AREA)
    try:r=M.scan(im)
    except Exception as e:print('bad',f,e);continue
    for g in r['segs']:
        c=crop(r['image'],g.box);h,w=c.shape[:2]
        if h<18 or w<h*1.5:continue
        if h>96:c=cv2.resize(c,(max(8,int(w*96/h)),96),interpolation=cv2.INTER_AREA)
        c=c if c.ndim==2 else cv2.cvtColor(c,cv2.COLOR_BGR2GRAY);R['png'].append(cv2.imencode('.jpg',c,[1,90])[1].tobytes());R['page'].append(os.path.basename(f));R['fast'].append(g.text);R['mini'].append(B(c)[0]);R['conf'].append(float(g.conf))
    if i%20==19:print(s,a,i+1,'of',len(T),'lines',len(R['png']),flush=True)
pq.write_table(pa.table(R),out);print('DONE',s,a,len(R['png']),flush=True)
