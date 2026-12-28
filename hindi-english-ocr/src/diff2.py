"""where a newer model got worse. usage: diff2.py OLD NEW SET N"""
import sys;sys.path.insert(0,'src');import cv2,numpy as np,pyarrow.parquet as pq;from ourrec import Our;from common import score,norm
from concurrent.futures import ThreadPoolExecutor
t=pq.read_table(f'data/test/{sys.argv[3]}.parquet').to_pydict();n=int(sys.argv[4]);I=[cv2.imdecode(np.frombuffer(b,np.uint8),0) for b in t['png'][:n]];G=t['text'][:n]
def go(o): g=Our(o,1);return [g(im)[0] for im in I]
with ThreadPoolExecutor(2) as e: A,B=e.map(go,sys.argv[1:3])
print('old',score(A,G)['CER'],'new',score(B,G)['CER'])
for i,(a,b,g) in enumerate(zip(A,B,G)):
    if norm(b)!=norm(g) and norm(a)==norm(g): print(i,I[i].shape,'NEW:',b,'| TRUE:',g)
