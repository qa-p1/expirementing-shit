"""what does the model still get wrong? usage: errors.py ONNX SET N"""
import sys,collections;sys.path.insert(0,'src');import cv2,numpy as np,pyarrow.parquet as pq;from common import *;from minipini import Reader;from rapidfuzz.distance import Levenshtein as L
r=Reader(sys.argv[1],'exp/words.bin',2);t=pq.read_table(f'data/test/{sys.argv[2]}.parquet').to_pydict();import random;I=random.Random(9).sample(range(len(t['text'])),int(sys.argv[3]));tot=0;K=collections.Counter();S=collections.Counter();W=[]
for i in I:
    g=norm(t['text'][i]);p=norm(r(cv2.imdecode(np.frombuffer(t['png'][i],np.uint8),0))[0]);tot+=len(g);d=L.distance(p,g)
    for o in L.editops(p,g):
        a=p[o.src_pos] if o.tag!='insert' else '';b=g[o.dest_pos] if o.tag!='delete' else '';K['capitals' if a.lower()==b.lower() and a else 'spaces' if ' ' in (a,b) and '' in (a,b) else 'punctuation' if not (a+b).isalnum() and not any(c.isalnum() for c in a+b) else 'letters']+=1;S[(a or '-',b or '-')]+=1
    W.append((d/max(1,len(g)),d,p,g))
print('letters wrong %',round(100*sum(K.values())/tot,2),{k:round(100*v/tot,2) for k,v in K.most_common()});W.sort(key=lambda x:-x[1]);n=sum(w[1] for w in W);c=0
print('worst 10% of lines cause',round(100*sum(w[1] for w in W[:len(W)//10])/n),'% of all errors');print(S.most_common(28))
for w in W[:22]: print(' read:',w[2],'\n true:',w[3])
