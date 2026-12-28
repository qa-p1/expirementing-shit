"""cut handwritten numbers into single digits, kept per writer, as ink maps. usage: bank.py nist PART PARTS | cvl | join
writers of the exam (NIST group hsf_4, CVL writers ending in 7) go to separate files and are never trained on"""
import sys,os,json,pickle,zipfile,glob,collections;sys.path.insert(0,'src');import cv2,numpy as np;cv2.setNumThreads(1)
def ink(g):
    """0..1 darkness of the pen on its paper"""
    g=g.astype(np.float32); k=cv2.getStructuringElement(cv2.MORPH_RECT,(31,31)); bg=cv2.GaussianBlur(cv2.morphologyEx(cv2.copyMakeBorder(g,20,20,20,20,cv2.BORDER_REPLICATE),cv2.MORPH_CLOSE,k),(0,0),9)[20:-20,20:-20]; d=np.clip(1-g/np.maximum(bg,1),0,1); t=np.percentile(d,99.3); return np.clip((d-.12*t)/(.75*t+1e-6),0,1)
def cut(a,t,lo=.45,wide=1.7):
    """one ink map per digit, or None when they do not come apart cleanly"""
    b=(a>.35).astype(np.uint8); n,l,s,_=cv2.connectedComponentsWithStats(cv2.dilate(b,np.ones((3,3),np.uint8)),connectivity=8); c=[[s[i][0],s[i][0]+s[i][2],[i]] for i in range(1,n) if s[i][4]>25]; c.sort(); m=[]
    for x in c:
        if m and min(m[-1][1],x[1])-max(m[-1][0],x[0])>.45*min(m[-1][1]-m[-1][0],x[1]-x[0]): m[-1]=[min(m[-1][0],x[0]),max(m[-1][1],x[1]),m[-1][2]+x[2]]
        else: m.append(x)
    if len(m)!=len(t): return None
    o=[]
    for x0,x1,ids in m:
        k=np.isin(l,ids); r=np.where(k.any(1))[0]; o.append((int(r[0]),int(r[-1])+1,(a*k)[r[0]:r[-1]+1,x0:x1]))
    h=[q[1]-q[0] for q in o]; H=np.median(h); B=np.median([q[1] for q in o])
    if min(h)<lo*H or max(h)>1.9*H or any(q[2].shape[1]> wide*H for q in o): return None
    f=40/H; return [(d,round((q[1]-B)*f),(cv2.resize(q[2],(max(3,round(q[2].shape[1]*f)),max(6,round(q[2].shape[0]*f))),interpolation=cv2.INTER_AREA)*255).clip(0,255).astype(np.uint8)) for d,q in zip(t,o)]
if __name__=='__main__':
    os.makedirs('data/bank',exist_ok=True); B=collections.defaultdict(lambda:collections.defaultdict(list)); ok=n=0
    if sys.argv[1]=='nist':
        from minipini import Reader; from rapidfuzz.distance import Levenshtein as L_; RD=Reader('exp/s3_int8.onnx',None,1); bad=0; a,p=int(sys.argv[2]),int(sys.argv[3]); sys.argv=['nist.py','none']; exec(open('src/nist.py').read().split("if sys.argv[1]=='labels':")[0]); L=json.load(open('data/raw/nist/labels.json'))
        for f in F[a::p]:
            im=load(f); R=boxes(im)
            if not R: continue
            for i,row in enumerate(R):
                for j,(x,y,w,z) in enumerate(row):
                    t='0123456789' if i==0 else L[tpl(f)].get(f'{i},{j}')
                    if not t: continue
                    n+=1; c=cut(cv2.GaussianBlur((im[y+5:y+z-5,x+6:x+w-6]<128).astype(np.float32),(0,0),.8),t)
                    if c and L_.normalized_distance(''.join(ch for ch in RD(cv2.GaussianBlur(im[y+5:y+z-5,x+6:x+w-6],(0,0),.8))[0] if ch.isdigit()),t)>.5: bad+=1; c=None   # the writer wrote another number
                    if c: ok+=1; [B[('x' if 'hsf_4' in f else 't')+'n'+f[-12:-4]][d].append((o,m)) for d,o,m in c]
        out=f'data/bank/nist_{a}.pkl'; print('other number written',bad)
    elif sys.argv[1]=='cvl':
        for s in('train','eval'):
            z=zipfile.ZipFile(f'data/raw/cvl/cvl-strings-{s}.zip')
            for f in z.namelist():
                if not f.endswith('.png'): continue
                t,w=f.split('/')[-1].split('-')[:2]; g=cv2.imdecode(np.frombuffer(z.read(f),np.uint8),0); n+=1
                if g is None: continue
                g=cv2.resize(g,None,fx=80/g.shape[0],fy=80/g.shape[0],interpolation=cv2.INTER_AREA) if g.shape[0]>80 else g; c=cut(ink(g),t)
                if c: ok+=1; [B[('x' if w[-1]=='7' else 't')+'c'+w][d].append((o,m)) for d,o,m in c]
        out='data/bank/cvl.pkl'
    pickle.dump({k:dict(v) for k,v in B.items()},open(out,'wb')); print(out,'numbers',n,'cut cleanly',ok,'writers',len(B),'exam writers',sum(k[0]=='x' for k in B),'digits',sum(len(x) for v in B.values() for x in v.values()),flush=True)
