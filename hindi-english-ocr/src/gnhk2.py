"""GNHK training pages: lines that were dropped because one word is marked %unreadable% etc.: keep the runs of good words around the marks"""
import sys;sys.path.insert(0,'src');import gnhk;from gnhk import *;from shard import Writer
G={}
def L2(ann):
    D={}
    for w in ann:D.setdefault(w['line_idx'],[]).append(w)
    good=gnhk.lines0(ann);out=[]
    for ws in D.values():
        if not any(w['text'].startswith('%') or w.get('type')!='H' for w in ws):continue
        ws.sort(key=lambda w:P(w)[:,0].mean());run=[]
        for w in ws+[None]:
            if w is not None and not w['text'].startswith('%') and w.get('type')=='H':run.append(w);continue
            if run and len(' '.join(x['text'] for x in run))>1:out.append((np.concatenate([P(x) for x in run]),'\x01'+' '.join(x['text'] for x in run)))
            run=[]
    return good+out if out else []
gnhk.lines0=gnhk.lines;gnhk.lines=L2
def pg(r):return [(a,b[1:]) for a,b in ((x[0],x[1]) for x in page(r)) if b.startswith('\x01')]
if __name__=='__main__':
    rows=[r for f in('gnhk_train0','gnhk_train1') for b in pq.ParquetFile(f'data/raw/{f}.parquet').iter_batches(20) for r in b.to_pylist() if '%' in r['annotations']]
    CS=set(open('data/charset.txt',encoding='utf8').read().rstrip('\n'));W=Writer('data/shards/gnhk2');print(len(rows),'pages',flush=True)
    with Pool(2) as p:X=[y for x in p.imap(pg,rows,2) for y in x]
    for b,t in X:
        im=cv2.imdecode(np.frombuffer(b,np.uint8),0)
        if all(c in CS for c in t) and min(im.shape)>=8:W.add(im,t,'gnhk')
    print(W.close(),W.t[:12])
