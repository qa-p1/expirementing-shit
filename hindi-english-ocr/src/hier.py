"""HierText (CC BY-SA 4.0): real photos of the world, lines marked handwritten or printed -> data/hold5/ht{h,p}_*. usage: hier.py DIR SPLIT"""
import sys,os,json,gzip,tarfile,random,threading;sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
import cv2,numpy as np;from shard import Writer;from common import norm;cv2.setNumThreads(1)
D,S=sys.argv[1:3];CS=set(open('data/charset.txt',encoding='utf8').read().rstrip('\n'));os.makedirs('data/hold5',exist_ok=True);r=random.Random(5)
A={}
for a in json.load(gzip.open(f'{D}/{S}.jsonl.gz','rt'))['annotations']: A[a['image_id']]=a
print(S,'pages',len(A),flush=True)
def crop(im,w):
    """straight strip around the words of one line"""
    P=np.concatenate([np.float32(x['vertices']) for x in w]); f=[np.float32(x['vertices']).mean(0) for x in w]
    if len(w)>1 and np.linalg.norm(f[-1]-f[0])>5: d=f[-1]-f[0]
    else:
        v=np.float32(w[0]['vertices']); d=v[1]-v[0] if len(v)==4 else cv2.boxPoints(cv2.minAreaRect(v))[2]-cv2.boxPoints(cv2.minAreaRect(v))[1]
    d=d/(np.linalg.norm(d)+1e-6)
    if d[0]<.8: return None                                              # upright, left to right only
    n=np.array([-d[1],d[0]],np.float32); X,Y=P@d,P@n; x0,x1,y0,y1=X.min(),X.max(),Y.min(),Y.max(); h=y1-y0; m=.08*h; x0-=m;x1+=m;y0-=m;y1+=m; W,H=int(x1-x0),int(y1-y0)
    if H<14 or W<8 or W>40*H: return None
    k=min(1,64/H); q=np.float32([d*x0+n*y0,d*x1+n*y0,d*x0+n*y1]); return cv2.warpAffine(im,cv2.getAffineTransform(q,np.float32([[0,0],[W*k,0],[0,H*k]])),(max(8,int(W*k)),max(14,int(H*k))),flags=cv2.INTER_AREA,borderMode=cv2.BORDER_REPLICATE)
H=Writer(f'data/hold5/hth_{S}');Q=Writer(f'data/hold5/htp_{S}');c=dict(pages=0,hand=0,print=0,odd=0)
with tarfile.open(f'{D}/{S}.tgz','r|gz') as T:
    for m in T:
        k=os.path.basename(m.name).split('.')[0]
        if not m.isfile() or k not in A: continue
        L=[l for p in A[k]['paragraphs'] for l in p['lines'] if l.get('legible') and not l.get('vertical') and l.get('words') and all(w['legible'] and not w.get('vertical') for w in l['words'])]
        hw=[l for l in L if all(w.get('handwritten') for w in l['words'])]; pr=[l for l in L if not any(w.get('handwritten') for w in l['words'])]; pr=r.sample(pr,min(len(pr),4)); c['pages']+=1
        if not hw and not pr: continue
        im=cv2.imdecode(np.frombuffer(T.extractfile(m).read(),np.uint8),0)
        if im is None: continue
        for g,W,n in((hw,H,'hand'),(pr,Q,'print')):
            for l in g:
                t=norm(' '.join(w['text'] for w in l['words']))
                if not t or not set(t)<=CS: c['odd']+=1; continue
                q=crop(im,l['words'])
                if q is None or q.shape[1]*48/q.shape[0]<2.2*len(t): c['odd']+=1; continue
                W.add(q,t,'ht_hand' if n=='hand' else 'ht_print'); c[n]+=1
        if c['pages']%1000==0: print(c,flush=True)
H.close();Q.close();print('DONE',c,flush=True)
