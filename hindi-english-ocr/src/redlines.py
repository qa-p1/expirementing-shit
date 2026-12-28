"""real handwriting photos without answers (Hugging Face arnaudstiegler/reddit_handwriting, Apache 2.0) -> line pictures for a teacher to read. usage: redlines.py PART PARTS"""
import sys,os,time,hashlib,urllib.request;sys.path.insert(0,'src');import cv2,numpy as np,pyarrow as pa,pyarrow.parquet as pq;from minipini import *
a,p=int(sys.argv[1]),int(sys.argv[2]);cv2.setNumThreads(1);F=[f'test-{i:05d}-of-00019' for i in range(19)]+[f'train-{i:05d}-of-00030' for i in range(30)]
M=MiniPini('exp/s4m_int8.onnx',threads=1);tot=0
for f in F[a::p]:
    o=f'data/lines/red_{f}.parquet'
    if os.path.exists(o):continue
    q=f'data/raw/reddit/{f}.parquet'
    for k in range(6):
        try:
            r=urllib.request.urlopen(f'https://huggingface.co/datasets/arnaudstiegler/reddit_handwriting/resolve/main/data/{f}.parquet',timeout=120)
            with open(q,'wb') as g:
                while b:=r.read(1<<22):g.write(b)
            break
        except Exception as e:print(f,'retry',str(e)[:60],flush=True);time.sleep(15*(k+1))
    else:print(f,'GIVEN UP',flush=True);continue
    R=dict(png=[],page=[],fast=[],conf=[],h=[]);t0=time.time();n=0
    for b in pq.ParquetFile(q).iter_batches(8,columns=['image']):
        for r in b.to_pylist():
            try:
                im=cv2.imdecode(np.frombuffer(r['image']['bytes'],np.uint8),1);id=hashlib.md5(cv2.resize(im,(32,32)).tobytes()).hexdigest()[:12];s=2400/max(im.shape[:2])
                if s<1:im=cv2.resize(im,None,fx=s,fy=s,interpolation=cv2.INTER_AREA)
                z=M.scan(im)
            except Exception as e:print('bad',type(e).__name__,str(e)[:80],flush=True);continue
            n+=1
            for g in z['segs']:
                c=crop(z['image'],g.box);h,w=c.shape[:2]
                if h<14 or w<20 or w<h*.8:continue
                if h>96:c=cv2.resize(c,(max(8,int(w*96/h)),96),interpolation=cv2.INTER_AREA)
                R['png'].append(cv2.imencode('.jpg',c,[1,90])[1].tobytes());R['page'].append(id);R['fast'].append(g.text);R['conf'].append(float(g.conf));R['h'].append(h)
    pq.write_table(pa.table(R),o+'.tmp');os.replace(o+'.tmp',o);os.remove(q);tot+=len(R['png']);print(f,n,'photos',len(R['png']),'lines',f'{time.time()-t0:.0f}s','all',tot,flush=True)
print('DONE',a,tot,flush=True)
