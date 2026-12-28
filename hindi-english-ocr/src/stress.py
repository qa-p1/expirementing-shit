"""does the scanner lose lines when the same page is photographed slightly differently? usage: stress.py PHOTO TRUTH N [SEED]"""
import sys,random;sys.path.insert(0,'src');import cv2,numpy as np;from minipini import *;from rapidfuzz.distance import Levenshtein as L;from rapidfuzz import fuzz
from concurrent.futures import ThreadPoolExecutor
im=cv2.imread(sys.argv[1]);T=[l for l in open(sys.argv[2],encoding='utf8').read().split('\n') if l.strip()];full=' '.join(T);N=int(sys.argv[3]);sd=int(sys.argv[4]) if len(sys.argv)>4 else 0;M=[MiniPini('exp/s3_int8.onnx',threads=1) for _ in range(4)]
def vary(i):
    r=random.Random(1000*sd+i);np.random.seed(i);k=r.choice([.85,1,1,1.3,1.7,2.1,2.6]);x=cv2.resize(im,None,fx=k,fy=k*r.uniform(.97,1.03),interpolation=cv2.INTER_CUBIC if k>1 else cv2.INTER_AREA)
    if r.random()<.6: x=cv2.GaussianBlur(x,(0,0),r.uniform(.4,1.1)*k)
    if r.random()<.5: h,w=x.shape[:2];x=cv2.warpAffine(x,cv2.getRotationMatrix2D((w/2,h/2),r.uniform(-1.5,1.5),1),(w,h),borderMode=cv2.BORDER_REPLICATE)
    x=np.clip(255*(x/255.)**r.uniform(.7,1.5)*r.uniform(.75,1.05)+np.random.normal(0,r.uniform(0,6),x.shape),0,255).astype(np.uint8);return cv2.imdecode(cv2.imencode('.jpg',x,[1,r.choice([40,60,80,95])])[1],1)
def one(i):
    o=M[i%4].scan(vary(i));t=[g for g in o['lines']];miss=[k for k,l in enumerate(T) if max([fuzz.partial_ratio(l,q) if len(q)>=.6*len(l) else 0 for q in t]+[0])<70];return i,miss,100*L.distance(' '.join(' '.join(t).split()),full)/len(full)
def run(j): return [one(i) for i in range(j,N,4)]
with ThreadPoolExecutor(4) as e: R=sorted(sum(e.map(run,range(4)),[]))
c=[r[2] for r in R];print(f'{N} variations: lines lost {sum(len(r[1]) for r in R)} of {N*len(T)}, in {sum(bool(r[1]) for r in R)} photos | letters wrong: middle {np.median(c):.1f}% mean {np.mean(c):.1f}% worst {max(c):.1f}%');print('worst cases',sorted([(round(r[2],1),r[0],r[1]) for r in R],reverse=True)[:12])
