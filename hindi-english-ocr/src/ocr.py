"""Full-page OCR: tiny line detector (1.8 MB) + recogniser. Pure onnxruntime + OpenCV."""
import sys,os; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
import numpy as np,cv2,onnxruntime as ort
def sess(p,t=2): o=ort.SessionOptions(); o.log_severity_level=4; o.intra_op_num_threads=t; return ort.InferenceSession(p,o,providers=['CPUExecutionProvider'])
class Detector:
    def __init__(s,path='models/PP-OCRv6_tiny_det/inference.onnx',side=1280,thr=.2,box=.4,unclip=1.5): s.s=sess(path); s.i=s.s.get_inputs()[0].name; s.side,s.thr,s.box,s.un=side,thr,box,unclip
    def __call__(s,im):
        H0,W=im.shape[:2]; k=min(1.6 if max(H0,W)<900 else 1.,s.side/max(H0,W)); h,w=[max(32,int(round(v*k/32))*32) for v in (H0,W)]
        x=((cv2.resize(im,(w,h)).astype(np.float32)/255-[.485,.456,.406])/[.229,.224,.225]).astype(np.float32).transpose(2,0,1)[None]; p=s.s.run(None,{s.i:x})[0][0,0]; F=[]
        for c in cv2.findContours((p>s.thr).astype(np.uint8),cv2.RETR_LIST,cv2.CHAIN_APPROX_SIMPLE)[0]:
            r=s.fit(p,c)
            if r: F.append((r,c))
        L=[r[1][1] for r,_ in F if r[1][0]>4*r[1][1]]; H=float(np.median(L)) if len(L)>3 else 0; out=[]
        for r,c in F: out+=s.split(p,r,c,H) if H and r[1][1]>1.55*H and r[1][0]>1.5*H else [r]
        R=[]
        for (cx,cy),(a,b),t in out:
            d=a*b*s.un/(2*(a+b)); a,b=a+2*d,b+2*d; P=cv2.boxPoints(((cx,cy),(a,b),t))*[W/w,H0/h]; R.append(((cx*W/w,cy*H0/h),(a*W/w,b*H0/h),t,P))
        return R
    def fit(s,p,c):
        """straight box around one blob, or None when it is too small or too unsure"""
        if len(c)<3: return None
        (cx,cy),(a,b),t=cv2.minAreaRect(c)
        if min(a,b)<3: return None
        x0,y0,ww,hh=cv2.boundingRect(c); q=np.zeros((hh,ww),np.uint8); cv2.drawContours(q,[c-[x0,y0]],-1,1,-1)
        if p[y0:y0+hh,x0:x0+ww][q.astype(bool)].mean()<s.box: return None
        if a<b: a,b,t=b,a,t-90
        while t>45: t-=90; a,b=b,a
        while t<-45: t+=90; a,b=b,a
        return (cx,cy),(a,b),t
    def split(s,p,r,c,H,deep=0):
        """a blob taller than one line is several lines that touch: be stricter until they come apart, else cut between them"""
        x0,y0,ww,hh=cv2.boundingRect(c); q=np.zeros((hh,ww),np.uint8); cv2.drawContours(q,[c-[x0,y0]],-1,1,-1); z=p[y0:y0+hh,x0:x0+ww]*q
        half=None; u=np.deg2rad(r[2]); line=lambda g:(g[0],(g[1][0]+.3*H,max(g[1][1],H)),g[2])
        for thr in(.35,.5,.6,.7,.8,.88,.93,.96):
            S=[(g,k+[x0,y0]) for g,k in ((s.fit(p,k+[x0,y0]),k) for k in cv2.findContours((z>thr).astype(np.uint8),cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)[0]) if g and g[1][0]*g[1][1]>.25*H*H]
            M=[g for g,_ in S if g[1][0]>1.5*H]                            # a tall narrow thing (stamp, watermark, bracket) may tie lines together: it does not count
            if len(S)<2 or not M or sum(g[1][0] for g in M)<.55*r[1][0]: continue
            V=[(g[0][1]*np.cos(u)-g[0][0]*np.sin(u),g[0][0]*np.cos(u)+g[0][1]*np.sin(u),g[1][0]/2) for g in M]; top=max(g[1][1] for g in M); S=[(g,k) for g,k in S if g[1][0]>1.5*H or g[1][1]<1.45*H]
            stacked=any(abs(f[0]-g[0])>.6*H and min(f[1]+f[2],g[1]+g[2])-max(f[1]-f[2],g[1]-g[2])>.3*min(f[2],g[2]) for f in V for g in V)
            if top<1.45*H and (stacked or top<.55*r[1][1]): return [line(g) for g,_ in S]
            if stacked and top>=1.45*H and half is None and deep<3: half=S
        if half: return sum([s.split(p,g,k,H,deep+1) if g[1][1]>=1.45*H else [line(g)] for g,k in half],[])
        (cx,cy),(a,b),t=r; n=int(round(b/H)); 
        if n<2: return [r]
        A=cv2.getRotationMatrix2D((cx,cy),t,1); wa,hb=max(4,int(a)),max(4,int(b)); A[0,2]+=wa/2-cx; A[1,2]+=hb/2-cy; f=np.convolve(cv2.warpAffine(p,A,(wa,hb)).mean(1),np.ones(3)/3,'same'); e=[0]
        for k in range(1,n): m=k*hb/n; lo,hi=int(max(e[-1]+.4*H,m-.35*hb/n)),int(m+.35*hb/n)+1; e.append(lo+int(np.argmin(f[lo:hi])) if hi>lo else int(m))
        if any(f[k]>(.92 if a>7*b else .72)*min(f[x:k+1].max(),f[k:y].max()) for x,k,y in zip([0]+e[1:],e[1:],e[2:]+[hb])): return [r]          # no gap inside: one line of big letters
        e.append(hb); o=[]; u=np.deg2rad(t)
        for y,z in zip(e,e[1:]): v=(y+z)/2-hb/2; o.append(((cx-v*np.sin(u),cy+v*np.cos(u)),(a,max(4,z-y)),t))
        return o
def crop(im,b):
    (cx,cy),(w,h),t,_=b; M=cv2.getRotationMatrix2D((cx,cy),t,1); w,h=max(4,int(w)),max(4,int(h)); M[0,2]+=w/2-cx; M[1,2]+=h/2-cy; return cv2.warpAffine(im,M,(w,h),flags=cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE)
def rows(B):
    """group boxes into text lines, top to bottom, left to right (page tilt compensated)"""
    if not B: return []
    t=np.deg2rad(np.median([b[2] for b in B if b[1][0]>2*b[1][1]] or [0])); y=lambda b:b[0][1]*np.cos(t)-b[0][0]*np.sin(t); B=sorted(B,key=y); L=[]
    for b in B:
        for l in reversed(L[-3:]):
            if abs(np.mean([y(q) for q in l])-y(b))<.45*min(b[1][1],np.median([q[1][1] for q in l])): l.append(b); break
        else: L.append([b])
    return [sorted(l,key=lambda b:b[0][0]) for l in L]
class OCR:
    def __init__(s,rec,det=None): s.rec,s.det=rec,det or Detector()
    def __call__(s,im):
        out=[]
        for l in rows(s.det(im)):
            r=[(b,*s.rec(crop(im,b))) for b in l]; r=[x for x in r if x[1].strip()]
            if r: out.append(r)
        return out
    def text(s,im): return '\n'.join(' '.join(x[1] for x in l) for l in s(im))
if __name__=='__main__':
    from common import *; from onnx_rec import hub,Rec; import json,time
    m,name,n=sys.argv[1],sys.argv[2],int(sys.argv[3]); side=int(sys.argv[4]) if len(sys.argv)>4 else 1280; dn=sys.argv[5] if len(sys.argv)>5 else 'PP-OCRv6_tiny_det'
    r=hub(m) if os.path.exists(f'models/{m}/inference.yml') else __import__('ourrec').Our(m); o=OCR(r,Detector(f'models/{dn}/inference.onnx',side=side)); P,G=load(name); P,G=P[:n],G[:n]; t=time.time(); out=[o.text(cv2.imdecode(np.frombuffer(b,np.uint8),1)) for b in P]
    json.dump(out,open(f'out/page_{os.path.basename(m)}_{name}.json','w'),ensure_ascii=False); print('PAGE',m,dn,side,name,score(out,G),round((time.time()-t)/len(P),2),'s/page',flush=True)
