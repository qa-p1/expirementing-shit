"""more unlabelled Hindi handwriting (IIIT-INDIC-HW-WILD, word pictures from the web): read a tar straight from the web and keep a thin sample as small grey pictures. usage: hiwild.py TARNO KEEP_SHARE"""
import sys,tarfile,urllib.request,random,time;sys.path.insert(0,'src');import cv2,numpy as np,pyarrow as pa,pyarrow.parquet as pq
n,sh=int(sys.argv[1]),float(sys.argv[2]);r=random.Random(n);cv2.setNumThreads(1)
for k in range(8):
    try:u=urllib.request.urlopen(f'https://huggingface.co/datasets/evanilalitha/IIIT-INDIC-HW-WILD/resolve/main/images/hindi/hindi_{n:02d}.tar',timeout=120);break
    except Exception as e:print('retry',str(e)[:60],flush=True);time.sleep(20*(k+1))
R=dict(png=[],page=[]);t=time.time();z=tarfile.open(fileobj=u,mode='r|');c=0
for m in z:
    if not m.isfile():continue
    c+=1
    if r.random()>sh:continue
    im=cv2.imdecode(np.frombuffer(z.extractfile(m).read(),np.uint8),1)
    if im is None:continue
    h,w=im.shape[:2]
    if h<18 or w<h*.7 or w>h*14:continue
    if h>80:im=cv2.resize(im,(max(8,int(w*80/h)),80),interpolation=cv2.INTER_AREA)
    R['png'].append(cv2.imencode('.jpg',im,[1,90])[1].tobytes());R['page'].append(m.name.rsplit('_',1)[-1][:7])
pq.write_table(pa.table(R),f'data/lines/hiw_{n:02d}.parquet');print('DONE',n,c,'seen',len(R['png']),'kept',f'{time.time()-t:.0f}s',flush=True)
