"""Full-page OCR: tiny line detector (1.8 MB) + recogniser. Pure onnxruntime + OpenCV."""
import sys,os; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
import numpy as np,cv2,onnxruntime as ort
def sess(p,t=2): o=ort.SessionOptions(); o.log_severity_level=4; o.intra_op_num_threads=t; return ort.InferenceSession(p,o,providers=['CPUExecutionProvider'])
class Detector:
    def __init__(s,path='models/PP-OCRv6_tiny_det/inference.onnx',side=1280,thr=.2,box=.4,unclip=1.5): s.s=sess(path); s.i=s.s.get_inputs()[0].name; s.side,s.thr,s.box,s.un=side,thr,box,unclip
    def __call__(s,im):
        H,W=im.shape[:2]; k=min(1.6 if max(H,W)<900 else 1.,s.side/max(H,W)); h,w=[max(32,int(round(v*k/32))*32) for v in (H,W)]
        x=((cv2.resize(im,(w,h)).astype(np.float32)/255-[.485,.456,.406])/[.229,.224,.225]).astype(np.float32).transpose(2,0,1)[None]; p=s.s.run(None,{s.i:x})[0][0,0]; m=(p>s.thr).astype(np.uint8); out=[]
        for c in cv2.findContours(m,cv2.RETR_LIST,cv2.CHAIN_APPROX_SIMPLE)[0]:
            if len(c)<3: continue
            r=cv2.minAreaRect(c); (cx,cy),(a,b),t=r
            if min(a,b)<3: continue
            q=np.zeros_like(m); cv2.drawContours(q,[c],-1,1,-1); x0,y0,ww,hh=cv2.boundingRect(c); z=q[y0:y0+hh,x0:x0+ww].astype(bool)
            if p[y0:y0+hh,x0:x0+ww][z].mean()<s.box: continue
            d=a*b*s.un/(2*(a+b)); a,b=a+2*d,b+2*d
            if a<b: a,b,t=b,a,t-90
            while t>45: t-=90; a,b=b,a
            while t<-45: t+=90; a,b=b,a
            P=cv2.boxPoints(((cx,cy),(a,b),t))*[W/w,H/h]; out.append(((cx*W/w,cy*H/h),(a*W/w,b*H/h),t,P))
        return out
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
