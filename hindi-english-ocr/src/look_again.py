"""does a second look help when the reader is unsure? usage: look_again.py ONNX SET N PART PARTS"""
import sys,json;sys.path.insert(0,'src');import cv2,numpy as np,pyarrow.parquet as pq;from common import score,norm;from ourrec import Our;from lexdec import Lex
from rapidfuzz.distance import Levenshtein as Lv
r=Our(sys.argv[1],1);L=Lex('exp/words.bin',.2);S,N,a,b=sys.argv[2],int(sys.argv[3]),int(sys.argv[4]),int(sys.argv[5]);t=pq.read_table(f'data/test/{S}.parquet').to_pydict()
def P(im):
    w=max(8,min(2400,round(im.shape[1]*48/im.shape[0])));im=cv2.resize(im,(w,48),interpolation=cv2.INTER_AREA if im.shape[0]>48 else cv2.INTER_CUBIC);im=cv2.copyMakeBorder(im,0,0,0,(-w)%8+8,cv2.BORDER_CONSTANT,value=127);return r.s.run(None,{'x':((im.astype(np.float32)/255-.5)/.5)[None,None]})[0][0][:w//4+1].astype(np.float64)
def rd(p): k=p.argmax(1);T=[i for i,x in enumerate(k) if x and (i==0 or x!=k[i-1])];q=[p[i,k[i]] for i in T];return (float(np.mean(np.log(np.maximum(q,1e-4)))) if q else -9.),L(p,r.c)
def views(im):
    h,w=im.shape;m=int(np.median(im));yield cv2.copyMakeBorder(im,h//9,h//9,h//8,h//8,cv2.BORDER_REPLICATE);yield im[h//12:h-h//12];yield cv2.resize(im,(int(w*1.15),h));yield cv2.resize(im,(max(8,int(w*.87)),h));yield cv2.createCLAHE(2.,(2,8)).apply(im)
O=[]
for i in range(a,N,b):
    im=cv2.imdecode(np.frombuffer(t['png'][i],np.uint8),0);p=P(im);c,x=rd(p);o=[(c,x)]
    if c>-.03: O.append((x,x,x,t['text'][i],0));continue
    o+=[rd(P(v)) for v in views(im) if min(v.shape)>5];best=max(o)[1]
    med=min(o,key=lambda z:sum(Lv.normalized_distance(z[1],y[1])*np.exp(2*y[0]) for y in o)-.15*np.exp(z[0]))[1]     # the reading that agrees most with all the others
    O.append((x,best,med,t['text'][i],1))
json.dump(O,open(f'out/la_{S}_{a}.json','w'),ensure_ascii=False)
