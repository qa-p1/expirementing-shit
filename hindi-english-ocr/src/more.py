"""Bentham manuscripts (CC BY 4.0) and SROIE receipts (CC BY 4.0) -> line shards. usage: more.py parquet kind out part parts"""
import sys,json,re,ast;sys.path.insert(0,'src');import numpy as np,cv2,pyarrow.parquet as pq;from shard import Writer;from common import norm
f,kind,out,a,b=sys.argv[1],sys.argv[2],sys.argv[3],int(sys.argv[4]),int(sys.argv[5]);cv2.setNumThreads(1);CH=set(open('data/charset.txt',encoding='utf8').read().rstrip('\n'));W=Writer(out);bad=n=0;from ourrec import Our;from rapidfuzz.distance import Levenshtein as Lv;M0=Our('exp/s1b.onnx',1);sq=lambda s:re.sub(r'\s','',s)
J=lambda s:s if isinstance(s,(list,np.ndarray)) else (json.loads(s) if s.lstrip().startswith('[{"') or s.lstrip()=='[]' else ast.literal_eval(s))
def add(im,t):
    global bad
    t=norm(t).strip()
    if t and set(t)<=CH and im.size and min(im.shape[:2])>=9 and im.shape[1]*48/im.shape[0]>len(t)*3:
        p=norm(M0(im)[0])
        if kind=='receipt':
            if re.search(r'[A-Za-z]',t):
                if sq(p).upper()!=sq(t).upper(): bad+=1; return
                q=iter(sq(p)); t=''.join(c if c==' ' else next(q) for c in t)      # label's spacing, the picture's capitals
        elif Lv.normalized_distance(sq(p).lower(),sq(t).lower())>.42: bad+=1; return
        W.add(im,t,kind,90)
    else: bad+=1
F=pq.ParquetFile(f)
for g in range(F.num_row_groups):
    for i,r in enumerate(F.read_row_group(g).to_pylist()):
        n+=1
        if n%b!=a: continue
        im=cv2.imdecode(np.frombuffer(r['image']['bytes'],np.uint8),0)
        if im is None: continue
        if kind=='receipt':
            for t,(x0,y0,x1,y1) in zip(r['words'],r['bboxes']): h=y1-y0; x0,y0,x1,y1=[int(v) for v in(max(0,x0-.12*h),max(0,y0-.08*h),x1+.12*h,y1+.08*h)]; add(im[y0:y1,x0:x1],t)
            continue
        for l in J(r['lines']):
            t=l.get('text') or ''
            if not t or not l.get('coords') or re.search(r'[\[\]{}<>]|\.\.\.\.|\?\?',t): continue
            P=np.float32(l['coords']);bw=np.ptp(P[:,0]);bh=np.ptp(P[:,1])
            if bw<bh or bh<10: continue
            c,(w,h),ang=cv2.minAreaRect(P);
            if w<h: w,h,ang=h,w,ang-90
            while ang>45: ang-=180
            while ang<-45: ang+=180
            if abs(ang)>20: continue
            med=np.median([P[(P[:,0]>=x)&(P[:,0]<=x+bw/6),1].ptp() if hasattr(P,'ptp') else np.ptp(P[(P[:,0]>=x)&(P[:,0]<=x+bw/6),1]) for x in np.linspace(P[:,0].min(),P[:,0].max()-bw/6,6) if ((P[:,0]>=x)&(P[:,0]<=x+bw/6)).sum()>2] or [h]); h=max(12,med*1.7) if med>10 and h>1.9*med else h
            M=cv2.getRotationMatrix2D(c,ang,1);w,h=int(w+h*.2),int(h*1.08);M[0,2]+=w/2-c[0];M[1,2]+=h/2-c[1];add(cv2.warpAffine(im,M,(w,h),flags=cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE),re.sub(r'\s*_+\s*',' - ',t).replace('¬','-'))
print(out,W.close(),'bad',bad,flush=True)
