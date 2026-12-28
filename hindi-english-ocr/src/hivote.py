"""three readers vote on Hindi words without answers. usage: hivote.py IN.parquet OUT.json A.onnx B.onnx C.onnx"""
import sys,json,os;sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)));import pyarrow.parquet as pq,numpy as np,cv2;from multiprocessing import Pool
def init(m):
    global R;import onnxruntime as o;cv2.setNumThreads(1);from ourrec import Our;R=[Our(x,1) for x in m]
def one(b):
    im=cv2.imdecode(np.frombuffer(b,np.uint8),0);z=[]
    for r in R:q=r(im);z.append((q[0],round(float(q[1]),3) if len(q)>1 and np.isscalar(q[1]) else None))
    return z
if __name__=='__main__':
    P=pq.read_table(sys.argv[1],columns=['png']).to_pydict()['png']
    with Pool(int(os.environ.get('NP','9')),init,(sys.argv[3:],)) as p:json.dump(p.map(one,P,64),open(sys.argv[2],'w'),ensure_ascii=False)
    print('DONE',sys.argv[1],len(P),flush=True)
