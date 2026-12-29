"""the exams through the app's own reader. usage: [PARTNER=] pipe.py BIG N SET,.."""
import sys,os;sys.path.insert(0,'src');import cv2,numpy as np,pyarrow.parquet as pq,random;import minipini;from minipini import Reader;from common import score;import multiprocessing as mp
if os.environ.get('NOINK'):minipini.ink=lambda m:m;minipini.fixdate=lambda t:t
def run(a): R=Reader(sys.argv[1],os.environ.get('WORDS','exp/words.bin'),1,partner=os.environ.get('PARTNER') or None,third=os.environ.get('THIRDX') or None);o=[R(cv2.imdecode(np.frombuffer(b,np.uint8),0))[0] for b in a];return o+[getattr(R,'n',0)]
if __name__=='__main__':
    with mp.get_context('fork').Pool(4) as p:
        for s in sys.argv[3].split(','):
            T=pq.read_table(f'data/test/{s}.parquet').to_pydict();I=random.Random(2).sample(range(len(T['png'])),min(int(sys.argv[2]),len(T['png'])));O=[None]*len(I);q=0
            for j,r in enumerate(p.map(run,[[T['png'][i] for i in I[j::4]] for j in range(4)])):O[j::4]=r[:-1];q+=r[-1]
            print(s,f"{score(O,[T['text'][i] for i in I])['CER']:.2f} ({100*q/len(I):.0f}% by Fast)",end=' | ',flush=True)
    print()
