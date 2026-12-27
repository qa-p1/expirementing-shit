"""Recognition test sets: list of dict(png,text) saved as parquet. Seeds fixed; these images are never trained on."""
import pyarrow as pa,pyarrow.parquet as pq,random,json,io,sys,unicodedata
import numpy as np,cv2
from PIL import Image,ImageOps
R='data/raw/'; O='data/test/'
def save(n,rows):
    pq.write_table(pa.table({'png':[r[0] for r in rows],'text':[unicodedata.normalize('NFC',r[1]) for r in rows]}),O+n+'.parquet'); print(n,len(rows),flush=True)
def png(a): return cv2.imencode('.png',a)[1].tobytes()
def words(f,n,seed=7):
    p=pq.ParquetFile(f); N=p.metadata.num_rows; want=set(random.Random(seed).sample(range(N),n)); out=[];i=0
    for b in p.iter_batches(500,columns=['image','text']):
        for r in b.to_pylist():
            if i in want and r['text']: out.append((r['image']['bytes'],r['text']))
            i+=1
    return out
def gnhk():
    out=[]
    for b in pq.ParquetFile(R+'gnhk_test.parquet').iter_batches(20):
        for r in b.to_pylist():
            im=np.array(Image.open(io.BytesIO(r['image']['bytes'])).convert('RGB'))[:,:,::-1]
            L={}
            for w in json.loads(r['annotations']): L.setdefault(w['line_idx'],[]).append(w)
            for k,ws in L.items():
                if any(w['text'].startswith('%') or w.get('type')!='H' for w in ws): continue
                P=lambda w:np.array([[w['polygon'][f'x{i}'],w['polygon'][f'y{i}']] for i in range(4)],np.float32)
                ws.sort(key=lambda w:P(w)[:,0].mean()); q=np.concatenate([P(w) for w in ws])
                (cx,cy),(bw,bh),ang=cv2.minAreaRect(q)
                if bw<bh: bw,bh,ang=bh,bw,ang-90
                if ang>45: ang-=90
                if ang<-45: ang+=90
                if bh<12 or bw<12: continue
                M=cv2.getRotationMatrix2D((cx,cy),ang,1); W,H=int(bw+8),int(bh+6); M[0,2]+=W/2-cx; M[1,2]+=H/2-cy
                c=cv2.warpAffine(im,M,(W,H),borderMode=cv2.BORDER_REPLICATE)
                if H>160: c=cv2.resize(c,(int(W*160/H),160),interpolation=cv2.INTER_AREA)
                out.append((png(c),' '.join(w['text'] for w in ws)))
    random.Random(7).shuffle(out); return out[:1000]
def blocks(lang):
    out=[]
    for f in ('sarvam_a.parquet','sarvam_b.parquet','sarvam_small.parquet'):
        try:
            for b in pq.ParquetFile(R+f).iter_batches(100):
                out+= [(r['image']['bytes'],r['gt'],r['image_name']) for r in b.to_pylist() if r['language']==lang]
        except FileNotFoundError: pass
    return [v[:2] for v in {o[2]:o for o in out}.values()]

save("hand_en_wild",gnhk())
