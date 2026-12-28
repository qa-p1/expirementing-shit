"""scoreset.py ONNX [N]: letters wrong / exact on the first N items of each test set, one line"""
import sys;sys.path.insert(0,'src');import cv2,numpy as np,pyarrow.parquet as pq;from ourrec import Our;from common import score
g=Our(sys.argv[1],1);N=int(sys.argv[2]) if len(sys.argv)>2 else 250;z=[]
for s in('hand_hi_wild','hand_hi_clean','print_hi_word','hand_en_wild'):
    t=pq.read_table(f'data/test/{s}.parquet').to_pydict();n=N if s!='print_hi_word' else 2*N;q=score([g(cv2.imdecode(np.frombuffer(p,np.uint8),0))[0] for p in t['png'][:n]],t['text'][:n]);z.append(f"{s} {q['CER']}/{float(q['exact'])}")
print(f'{sys.argv[1].split("/")[-1]:18}',' | '.join(z),flush=True)
