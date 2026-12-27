"""Crop GNHK handwriting lines. Page rotation is inconsistent in the source, so pick the rotation that agrees with the labels."""
import sys; sys.path.insert(0,'src')
from common import *; from onnx_rec import hub
import io,json,random,pyarrow as pa
from PIL import Image,ImageOps
from multiprocessing import Pool
def P(w): return np.array([[w['polygon'][f'x{i}'],w['polygon'][f'y{i}']] for i in range(4)],np.float32)
def lines(ann):
    L={}
    for w in ann: L.setdefault(w['line_idx'],[]).append(w)
    out=[]
    for ws in L.values():
        if any(w['text'].startswith('%') or w.get('type')!='H' for w in ws): continue
        ws.sort(key=lambda w:P(w)[:,0].mean()); out.append((np.concatenate([P(w) for w in ws]),' '.join(w['text'] for w in ws)))
    return out
def crop(im,q):
    (cx,cy),(bw,bh),a=cv2.minAreaRect(q)
    if bw<bh: bw,bh,a=bh,bw,a-90
    while a>45: a-=90; bw,bh=bh,bw
    while a<-45: a+=90; bw,bh=bh,bw
    if min(bw,bh)<10: return None
    M=cv2.getRotationMatrix2D((cx,cy),a,1); W,H=int(bw+8),int(bh+6); M[0,2]+=W/2-cx; M[1,2]+=H/2-cy
    c=cv2.warpAffine(im,M,(W,H),borderMode=cv2.BORDER_REPLICATE)
    return cv2.resize(c,(max(1,int(W*96/H)),96),interpolation=cv2.INTER_AREA) if H>96 else c
R=None
def page(r):
    global R
    if R is None: R=hub('PP-OCRv6_small_rec'); R.s.set_providers(['CPUExecutionProvider']); cv2.setNumThreads(1)
    L=lines(json.loads(r['annotations']))
    if not L: return []
    base=np.array(Image.open(io.BytesIO(r['image']['bytes'])).convert('RGB'))[:,:,::-1]; probe=sorted(L,key=lambda l:-len(l[1]))[:4]; best=(9,None)
    for k in range(4):
        im=np.ascontiguousarray(np.rot90(base,k)); xy=np.concatenate([q for q,_ in L]).max(0)
        if xy[0]>im.shape[1]*1.02 or xy[1]>im.shape[0]*1.02: continue
        cs=[crop(im,q) for q,_ in probe]; e=np.mean([Lv.normalized_distance(R(c)[0].lower(),t.lower()) if c is not None else 1 for c,(_,t) in zip(cs,probe)])
        if e<best[0]: best=(e,im)
    if best[1] is None or best[0]>.8: return [('SKIP',r['filename'])]
    return [(cv2.imencode('.jpg',c,[1,92])[1].tobytes(),t) for q,t in L if (c:=crop(best[1],q)) is not None]
if __name__=='__main__':
    for out,fs in (('data/test/hand_en_wild.parquet',['gnhk_test']),('data/train_gnhk.parquet',['gnhk_train0','gnhk_train1'])):
        rows=[r for f in fs for b in pq.ParquetFile(f'data/raw/{f}.parquet').iter_batches(20) for r in b.to_pylist()]
        with Pool(4) as p: X=[y for x in p.imap(page,rows,2) for y in x]
        sk=[x for x in X if x[0]=='SKIP']; X=[x for x in X if x[0]!='SKIP']; random.Random(7).shuffle(X); pq.write_table(pa.table({'png':[x[0] for x in X],'text':[x[1] for x in X]}),out); print(out,'pages',len(rows),'skipped',len(sk),'lines',len(X),flush=True)
