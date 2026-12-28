"""errors on handwriting it trained on vs handwriting it never saw. usage: why.py ONNX PARQUET N SEED"""
import sys,random;sys.path.insert(0,'src');import cv2,numpy as np,pyarrow.parquet as pq;from ourrec import Our;from common import score
from rapidfuzz.distance import Levenshtein as Lv
g=Our(sys.argv[1],1);t=pq.read_table(sys.argv[2]).to_pydict();k=[c for c in t if c!='text'][0];n=len(t['text']);I=random.Random(int(sys.argv[4])).sample(range(n),min(n,int(sys.argv[3])))
P=[];T=[]
for i in I:
    b=t['png'][i] if 'png' in t else t[k][i];P.append(g(cv2.imdecode(np.frombuffer(b,np.uint8),0))[0]);T.append(t['text'][i])
q=score(P,T);h=[(len(x),Lv.distance(p,x)/max(1,len(x))) for p,x in zip(P,T)];b=lambda a,c:np.mean([e for l,e in h if a<=l<c] or [0])*100
print(sys.argv[2].split('/')[-1],n,'CER',q['CER'],'exact',float(q['exact']),f'| by length <8: {b(0,8):.1f}  8-25: {b(8,25):.1f}  25+: {b(25,999):.1f}',flush=True)
for p,x in list(zip(P,T))[:400]:
    if Lv.distance(p,x)>3: print('   ',p,' <<TRUE>> ',x)
