"""how far a shrunk model's answers drift from the full one (mean difference of the odds, and share of lines read differently). usage: drift.py FULL OTHER.."""
import sys,os;import numpy as np,cv2,pyarrow.parquet as pq,random,onnxruntime as rt
X=[]
for s in('hx_bill','hx_messy','hx_dates','hx_page_hi','hand_en_wild','hx_real'):
    T=pq.read_table(f'data/test/{s}.parquet')['png'].to_pylist()
    for b in random.Random(4).sample(T,16):m=cv2.imdecode(np.frombuffer(b,np.uint8),0);w=max(16,min(900,round(m.shape[1]*48/m.shape[0])))//8*8;X.append(((cv2.resize(m,(w,48),interpolation=cv2.INTER_AREA).astype(np.float32)/255-.5)/.5)[None,None])
S=lambda f:rt.InferenceSession(f,providers=['CPUExecutionProvider']);F=S(sys.argv[1]);P=[F.run(None,{'x':x})[0][0] for x in X]
for f in sys.argv[2:]:
    q=S(f);Q=[q.run(None,{'x':x})[0][0] for x in X];print(f'{os.path.basename(f):28} {os.path.getsize(f)/1e6:6.2f} MB | drift {1000*np.mean([np.abs(a-b).sum(1).mean() for a,b in zip(P,Q)]):6.2f} | lines with other letters {100*np.mean([(a.argmax(1)!=b.argmax(1)).any() for a,b in zip(P,Q)]):.0f}%',flush=True)
