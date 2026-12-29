"""handwritten lines out of a public archive of scanned office pages (Hugging Face pixparse/idl-wds, the UCSF Industry Documents Library). Only a slice of each file is streamed, nothing but the cut lines is kept.
usage: office.py PART PARTS MINUTES"""
import sys,os,io,json,time,tarfile,random,subprocess,urllib.request,hashlib,re;sys.path.insert(0,'src');import cv2,numpy as np,torch,pyarrow as pa,pyarrow.parquet as pq;from handprint import load,prep
a,p,mins=int(sys.argv[1]),int(sys.argv[2]),float(sys.argv[3]);torch.set_num_threads(1);cv2.setNumThreads(1);M=load();T0=time.time();r=random.Random(100+a);files=list(range(0,3000));random.Random(9).shuffle(files);tmp=f'/tmp/claude-0/s/202613888399/scratchpad/of{a}';os.makedirs(tmp,exist_ok=True)
BAD=re.compile(r'(?i)ource:|ucsf|https?|www\.|industrydoc');R=dict(png=[],doc=[],text=[],score=[],hand=[]);part=0;docs=0;hd=0
def save():
    global R,part
    if R['png']:pq.write_table(pa.table(R),f'data/office/of_{a}_{part:03d}.parquet');part+=1;R={k:[] for k in R}
def page(pdf,n):
    f=f'{tmp}/x';open(f+'.pdf','wb').write(pdf)
    try:subprocess.run(['pdftoppm','-gray','-r','200','-f',str(n+1),'-l',str(n+1),'-singlefile',f+'.pdf',f],capture_output=True,timeout=15);im=cv2.imread(f+'.pgm',0)
    except Exception:im=None
    if os.path.exists(f+'.pgm'):os.remove(f+'.pgm')
    return im
def doc(k,js,pdf):
    global hd
    C=[]
    for n,g in enumerate(json.loads(js)['pages'][:12]):
        q=[]
        for t,b,s in zip(g['text'],g['bbox'],g['score']):
            s=s/100 if s>1 else s
            if .3<s<.985 and len(t)>=3 and sum(c.isalnum() for c in t)>=3 and .009<b[3]<.07 and b[2]>1.1*b[3] and not BAD.search(t):q.append((t,b,s))
        if q:C.append((np.mean([s for _,_,s in q])-.02*min(len(q),12),n,q))
    C.sort(key=lambda x:x[0]);got=0
    for _,n,q in C[:3]:
        im=page(pdf,n)
        if im is None:continue
        H,W=im.shape;r.shuffle(q);X=[]
        for t,b,s in q[:40]:
            x,y,w,h=b;c=im[max(0,int((y-.18*h)*H)):int((y+1.18*h)*H),max(0,int(x*W-.25*h*H)):int((x+w)*W+.25*h*H)]
            if c.shape[0]<16 or c.shape[1]<24 or c.std()<12:continue
            X.append((t,s,c))
        if not X:continue
        with torch.no_grad():z=M(torch.tensor(np.stack([prep(c) for _,_,c in X]))[:,None]).sigmoid().tolist()
        for (t,s,c),v in zip(X,z):
            if v<.9 or got>=14:continue
            if c.shape[0]>96:c=cv2.resize(c,(max(8,int(c.shape[1]*96/c.shape[0])),96),interpolation=cv2.INTER_AREA)
            R['png'].append(cv2.imencode('.png',c)[1].tobytes());R['doc'].append(k);R['text'].append(t);R['score'].append(float(s));R['hand'].append(float(v));got+=1
    hd+=got>0
for f in files[a::p]:
    if time.time()-T0>mins*60:break
    try:
        q=urllib.request.Request(f'https://huggingface.co/datasets/pixparse/idl-wds/resolve/main/idl-train-{f:05d}.tar',headers={'Range':'bytes=0-104857599'});u=urllib.request.urlopen(q,timeout=60);t=tarfile.open(fileobj=io.BufferedReader(u,1<<20),mode='r|');cur={}
        for m in t:
            if not m.isfile():continue
            k,e=m.name.rsplit('.',1)
            if e not in('json','pdf') or m.size>6e6:continue
            if cur.get('k')!=k:cur={'k':k}
            cur[e]=t.extractfile(m).read()
            if 'json' in cur and 'pdf' in cur:
                docs+=1
                try:doc(k,cur['json'],cur['pdf'])
                except Exception as x:pass
                cur={'k':k}
            if time.time()-T0>mins*60:break
    except Exception as x:
        if 'end of' not in str(x) and 'ReadError' not in type(x).__name__:print(f,type(x).__name__,str(x)[:80],flush=True);time.sleep(3)
    print(f'{(time.time()-T0)/60:.1f} min docs {docs} with handwriting {hd} lines {len(R["png"])+part*1000}',flush=True)
    if len(R['png'])>=1000:save()
save();print('END',docs,hd,flush=True)
