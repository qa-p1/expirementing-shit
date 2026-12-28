"""the two alphabet boxes of every NIST form -> single letters per writer. usage: letters.py labels | make PART PARTS"""
import sys,os,json,pickle,collections,random;sys.path.insert(0,'src');A=list(sys.argv);sys.argv=['nist.py','none'];exec(open('src/nist.py').read().split("if sys.argv[1]=='labels':")[0]);from bank import cut
def wide(im):
    H,W=im.shape;b=(im<128).astype(np.uint8)*255;h=cv2.morphologyEx(b,cv2.MORPH_OPEN,np.ones((1,70),np.uint8));v=cv2.morphologyEx(b,cv2.MORPH_OPEN,np.ones((45,1),np.uint8));C,_=cv2.findContours(255-cv2.dilate(h|v,np.ones((5,5),np.uint8)),cv2.RETR_CCOMP,cv2.CHAIN_APPROX_SIMPLE);B=sorted({cv2.boundingRect(c) for c in C if .45*H<cv2.boundingRect(c)[1]<.68*H},key=lambda q:q[1]);B=[q for q in B if q[2]>1800 and 65<q[3]<100];return B if len(B)==2 else None
if A[1]=='labels':
    from concurrent.futures import ThreadPoolExecutor;from minipini import Reader;r=Reader('exp/s3_int8.onnx',None,1);by=collections.defaultdict(list);[by[tpl(f)].append(f) for f in F]
    def one(k):
        V=[collections.defaultdict(collections.Counter) for _ in range(2)]
        for f in random.Random(2).sample(by[k],min(8,len(by[k]))):
            im=load(f);B=wide(im)
            if not B: continue
            for q,(x,y,w,z) in enumerate(B):
                g=im[max(0,y-54):y-7,x:x+w];c=np.where((g<128).any(0))[0]
                if len(c)<50: continue
                t=''.join(ch for ch in r(g[:,max(0,c[0]-10):c[-1]+10])[0] if ch.isalpha());t=t.upper() if q else t.lower()
                if len(t)==26: [V[q][i].update([ch]) for i,ch in enumerate(t)]
        o=[]
        for q in range(2):
            t=[V[q][i].most_common(1)[0][0] if V[q][i] else '?' for i in range(26)];full='ABCDEFGHIJKLMNOPQRSTUVWXYZ' if q else 'abcdefghijklmnopqrstuvwxyz';miss=set(full)-set(t);dup=[i for i,c in enumerate(t) if t.count(c)>1 or c not in full]
            if len(miss)==1 and len(dup)==2:                       # one letter misread as another one: the less certain place gets the missing letter
                i=min(dup,key=lambda i:V[q][i].most_common(1)[0][1]);t[i]=miss.pop()
            o.append(''.join(t) if sorted(t)==sorted(full) else '')
        return k,o
    with ThreadPoolExecutor(3) as e:O=dict(e.map(one,sorted(by)))
    json.dump(O,open('data/raw/nist/letters.json','w'));print('form types with small letters',sum(bool(v[0]) for v in O.values()),'capitals',sum(bool(v[1]) for v in O.values()),'of',len(O));print(O['20'])
else:
    a,p=int(A[2]),int(A[3]);L=json.load(open('data/raw/nist/letters.json'));B={};n=ok=bad=0;from minipini import Reader;from rapidfuzz.distance import Levenshtein as L_;RD=Reader('exp/s3_int8.onnx',None,1)
    for f in F[a::p]:
        im=load(f);w=wide(im)
        if not w: continue
        d={}
        for q,(x,y,ww,z) in enumerate(w):
            t=L[tpl(f)][q]
            if not t: continue
            n+=1;c=cut(cv2.GaussianBlur((im[y+5:y+z-5,x+6:x+ww-6]<128).astype(np.float32),(0,0),.8),t,.28,2.4)
            if not c or L_.normalized_distance(''.join(ch for ch in RD(im[y+4:y+z-4,x+5:x+ww-5])[0] if ch.isalnum()).lower(),t.lower())>.3: bad+=bool(c);continue
            if not q:                                              # some people wrote capitals in the box for small letters
                h={ch:m.shape[0] for ch,_,m in c};e=np.median([h[x] for x in 'acemnorsuvwxz'])/np.median([h[x] for x in 'bdhklt'])
                if e>.9: c=[(ch.upper(),o,m) for ch,o,m in c]
                elif e>.8: continue
            ok+=1;[d.setdefault(ch,[]).append((o,m)) for ch,o,m in c]
        if d:B[('x' if 'hsf_4' in f else 't')+'n'+f[-12:-4]]=d
    pickle.dump(B,open(f'data/bank/letters_{a}.pkl','wb'));print('part',a,'alphabets',n,'cut cleanly',ok,'writers',len(B),'wrong order, dropped',bad,flush=True)
