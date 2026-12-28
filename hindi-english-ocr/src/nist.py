"""NIST Special Database 19: numbers in boxes on forms, the right answer printed above each box. usage: nist.py labels | make PART PARTS | sheet"""
import sys,os,json,zipfile,collections,random;sys.path.insert(0,'src');import cv2,numpy as np;cv2.setNumThreads(1)
Z=zipfile.ZipFile('data/raw/nist/hsf_page.zip');F=sorted(x for x in Z.namelist() if x.endswith('.png'));ROWS=[[10,10,10],[2,3,4,5,6],[3,4,5,6,2],[4,5,6,2,3],[5,6,2,3,4],[6,2,3,4,5]]
def boxes(im):
    """the 28 number boxes in reading order, or None when the form does not look right"""
    b=(im<128).astype(np.uint8)*255; h=cv2.morphologyEx(b,cv2.MORPH_OPEN,np.ones((1,70),np.uint8)); v=cv2.morphologyEx(b,cv2.MORPH_OPEN,np.ones((45,1),np.uint8)); g=cv2.dilate(h|v,np.ones((5,5),np.uint8)); C,_=cv2.findContours(255-g,cv2.RETR_CCOMP,cv2.CHAIN_APPROX_SIMPLE); H,W=im.shape; B=[]
    for c in C:
        x,y,w,z=cv2.boundingRect(c)
        if 68<z<97 and 90<w<640 and .2*H<y<.55*H and cv2.contourArea(c)>.8*w*z: B.append((x,y,w,z))
    B.sort(key=lambda q:q[1]); R=[]
    for q in B:
        if R and abs(R[-1][-1][1]-q[1])<45: R[-1].append(q)
        else: R.append([q])
    R=[sorted(r) for r in R]; return R if [len(r) for r in R]==[len(r) for r in ROWS] else None
load=lambda f:cv2.imdecode(np.frombuffer(Z.read(f),np.uint8),0); tpl=lambda f:f[-6:-4]
if sys.argv[1]=='labels':
    from concurrent.futures import ThreadPoolExecutor; from minipini import Reader; r=Reader('exp/s3_int8.onnx',None,1); by=collections.defaultdict(list); [by[tpl(f)].append(f) for f in F]; print(len(by),'form types',sorted(len(v) for v in by.values())[:3])
    def one(k):
        V=collections.defaultdict(collections.Counter)
        for f in random.Random(1).sample(by[k],min(6,len(by[k]))):
            im=load(f); R=boxes(im)
            if not R: continue
            for a,row in enumerate(R):
                for b,(x,y,w,z) in enumerate(row):
                    if a==0: continue
                    t=r(im[max(0,y-52):y-6,x:x+w])[0]; t=''.join(c for c in t if c.isdigit()); V[f'{a},{b}'][t]+=len(t)==ROWS[a][b]
        return k,{q:c.most_common(1)[0] for q,c in V.items() if c.most_common(1)[0][1]>=3},sum(len(c)>0 for c in V.values())
    with ThreadPoolExecutor(4) as e: O=list(e.map(one,sorted(by)))
    json.dump({k:{q:t for q,(t,_) in v.items()} for k,v,_ in O},open('data/raw/nist/labels.json','w')); print('answers found',sum(len(v) for _,v,_ in O),'of',25*len(O)); print(O[0])
elif sys.argv[1]=='make':
    from shard import Writer; os.makedirs('data/hold6',exist_ok=True); a,p=int(sys.argv[2]),int(sys.argv[3]); L=json.load(open('data/raw/nist/labels.json')); W={k:Writer(f'data/hold6/{k}_{a}') for k in('numt','numx')}; bad=0; n=0
    for f in F[a::p]:
        im=load(f); R=boxes(im)
        if not R: bad+=1; continue
        for i,row in enumerate(R):
            for j,(x,y,w,z) in enumerate(row):
                t='0123456789' if i==0 else L[tpl(f)].get(f'{i},{j}')
                if not t: continue
                q=im[y+5:y+z-5,x+6:x+w-6]; c=np.where((q<128).sum(0)>1)[0]
                if len(c)<4 or c[-1]-c[0]<8*len(t): continue
                q=q[:,max(0,c[0]-12):c[-1]+13]; W['numx' if 'hsf_4' in f else 'numt'].add(cv2.GaussianBlur(q,(0,0),.8),t,'number'); n+=1
    [w.close() for w in W.values()]; print('part',a,'numbers',n,'forms skipped',bad,flush=True)
