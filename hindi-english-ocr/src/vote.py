"""label note lines where our model and the ready-made one agree and the words are real English. usage: vote.py ONNX I"""
import sys,re,collections;sys.path.insert(0,'src');from common import norm;from ourrec import Our;from shard import Writer;import cv2,numpy as np,pyarrow.parquet as pq
from rapidfuzz.distance import Levenshtein as L
i=int(sys.argv[2]);A=Our(sys.argv[1],1);sq=lambda s:re.sub(r'\s','',norm(s));c=collections.Counter()
for l in open('data/en.txt',encoding='utf8'):c.update(re.findall(r"[a-z']+",l.lower()))
W={w for w,k in c.items() if k>=6 and len(w)>1}|{'a','i'};CH=set(open('data/charset.txt',encoding='utf8').read().rstrip('\n'))
def words(t): w=re.findall(r"[A-Za-z']{2,}",t); return w,sum(x.lower().strip("'") in W for x in w)
t=pq.read_table(f'data/notes/{i}.parquet').to_pydict();w=Writer(f'data/shards/notes_{i}');n=0;S=[]
for b,v,cv in zip(t['png'],t['text'],t['conf']):
    im=cv2.imdecode(np.frombuffer(b,np.uint8),0);a,ca=A(im);a,v=norm(a),norm(v);n+=1
    if len(sq(a))<3 or L.normalized_distance(sq(a),sq(v))>.08: continue
    (wa,ka),(wv,kv)=words(a),words(v);g=max([(ka/max(1,len(wa)),ca,a,len(wa)),(kv/max(1,len(wv)),cv,v,len(wv))])
    if set(g[2])<=CH and (g[0]==1. and g[3] or (sq(a)==sq(v) and min(ca,cv)>.93 and g[0]>=.8)): w.add(im,g[2],'notes_en',90)
print('KEPT',w.close(),'of',n)
