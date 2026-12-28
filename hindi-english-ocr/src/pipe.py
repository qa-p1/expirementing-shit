"""the exams through the app's own reader. usage: [PARTNER=] pipe.py BIG N SET,.."""
import sys,os;sys.path.insert(0,'src');import cv2,numpy as np,pyarrow.parquet as pq,random;import minipini;from minipini import Reader;from common import score;import multiprocessing as mp
if os.environ.get('NOINK'):minipini.ink=lambda m:m
def run(a): R=Reader(sys.argv[1],'exp/words.bin',1,partner=os.environ.get('PARTNER') or None);return [R(cv2.imdecode(np.frombuffer(b,np.uint8),0))[0] for b in a]
if __name__=='__main__':
    with mp.get_context('fork').Pool(4) as p:
        for s in sys.argv[3].split(','):
            T=pq.read_table(f'data/test/{s}.parquet').to_pydict();I=random.Random(2).sample(range(len(T['png'])),min(int(sys.argv[2]),len(T['png'])));O=[None]*len(I)
            for j,r in enumerate(p.map(run,[[T['png'][i] for i in I[j::4]] for j in range(4)])):O[j::4]=r
            print(s,f"{score(O,[T['text'][i] for i in I])['CER']:.2f}",end=' | ',flush=True)
    print()
