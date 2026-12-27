import unicodedata,re,numpy as np,cv2,yaml,pyarrow.parquet as pq
from rapidfuzz.distance import Levenshtein as Lv
def norm(s):
    s=unicodedata.normalize('NFC',s)
    s=s.translate(str.maketrans({'‘':"'",'’':"'",'“':'"','”':'"','–':'-','—':'-','\u200c':'','\u200d':'','\u00a0':' '}))
    return re.sub(r'\s+',' ',s).strip()
def load(n):
    t=pq.read_table(f'data/test/{n}.parquet').to_pydict(); return t['png'],t['text']
def score(p,g):
    p=[norm(x) for x in p]; g=[norm(x) for x in g]
    ce=sum(Lv.distance(a,b) for a,b in zip(p,g)); cn=sum(map(len,g))
    we=sum(Lv.distance(a.split(),b.split()) for a,b in zip(p,g)); wn=sum(len(b.split()) for b in g)
    return dict(n=len(g),CER=round(100*ce/cn,2),WER=round(100*we/wn,2),exact=round(100*np.mean([a==b for a,b in zip(p,g)]),1))
