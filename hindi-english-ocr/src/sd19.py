"""NIST SD19 letters sorted by writer (by_write.zip): each person wrote the alphabet once in capitals and once in small letters, in random order. The reader gives the odds, the one-to-one rule decides. -> data/bank/lsd_PART.pkl. usage: sd19.py ONNX PART PARTS"""
import sys,zipfile,collections,pickle,glob,re;sys.path.insert(0,'src');import numpy as np,cv2;from scipy.optimize import linear_sum_assignment as LSA;from jury import ses,prep
if __name__=='__main__':
    a,p=int(sys.argv[2]),int(sys.argv[3]);Z=zipfile.ZipFile('data/raw/sd19/by_write.zip');G=collections.defaultdict(list)
    for x in Z.namelist():
        q=x.split('/')
        if x.endswith('.png') and q[3][0] in 'ul':G[q[2],q[3][0]].append(x)
    ID={};OFF=collections.defaultdict(list)
    for f in glob.glob('data/bank/nist_*.pkl'):
        for w in pickle.load(open(f,'rb')):ID[w[2:]]=w
    for f in glob.glob('data/bank/letters_*.pkl'):
        for d in pickle.load(open(f,'rb')).values():
            for c,v in d.items():OFF[c]+=[o for o,_ in v]
    OFF={c:float(np.median(v)) for c,v in OFF.items()};cs=['']+list(open('exp/v2c.chars.txt',encoding='utf8').read().rstrip('\n'));m=ses(sys.argv[1]);B={};n=k=0;W=sorted({w for w,_ in G if w in ID})[a::p]
    for w in W:
        d={};cap=None
        for case in 'ul':
            A='ABCDEFGHIJKLMNOPQRSTUVWXYZ' if case=='u' else 'abcdefghijklmnopqrstuvwxyz';I=[];S=[]
            for x in G.get((w,case),[]):
                im=cv2.imdecode(np.frombuffer(Z.read(x),np.uint8),0);ink=255-im;ys,xs=np.where(ink>110)
                if len(ys)<20:continue
                ink=ink[ys.min():ys.max()+1,xs.min():xs.max()+1];I.append(ink);h,z=ink.shape;H=max(h,44);c=np.full((round(H*1.3),z+round(H*.9)),255,np.uint8);y=round(H*1.12)-h;c[y:y+h,round(H*.45):round(H*.45)+z]=255-ink;X,t=prep(cv2.copyMakeBorder(c,0,0,0,0,cv2.BORDER_CONSTANT));P=m.run(None,{'x':X})[0][0][:t]
                S.append([np.log(max(P[:,cs.index(l)].max(),P[:,cs.index(l.swapcase())].max()*.6,1e-6)) for l in A])
            if len(I)<8:continue
            S=np.array(S);r,c=LSA(-S)
            if case=='u':cap=float(np.median([I[i].shape[0] for i in r]))
            if not cap or cap<14:continue
            f=40/cap
            for i,j in zip(r,c):
                n+=1;o=np.delete(S[i],j).max()
                if S[i,j]<-2.3 or S[i,j]<o-1.2:continue           # not convincing: leave this letter out
                q=I[i];k+=1;l=A[j];hh=q.shape[0]*f
                if not 9<=hh<=95:continue
                d.setdefault(l,[]).append((round(OFF.get(l,0)) if l in 'gjpqyQJ' else 0,cv2.resize(q,(max(3,round(q.shape[1]*f)),max(6,round(hh))),interpolation=cv2.INTER_AREA)))
        if len(d)>=12:B[ID[w]]=d
    pickle.dump(B,open(f'data/bank/lsd_{a}.pkl','wb'));print(a,'writers',len(B),'of',len(W),'letters',n,'kept',k,flush=True)
