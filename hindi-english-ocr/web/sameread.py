"""the phone's text decisions must equal the desktop's when both get the same odds. usage: sameread.py BIG SMALL N SET,.. [WIDE]"""
import sys,json,random,subprocess;sys.path.insert(0,'src');import cv2,numpy as np,pyarrow.parquet as pq;import minipini as o
R=o.Reader(sys.argv[1],'exp/words.bin',4,partner=sys.argv[2],third=sys.argv[5] if len(sys.argv)>5 else None);log=[]
class Tap:
    def __init__(s,x,n):s.x,s.n=x,n
    def run(s,a,b):r=s.x.run(a,b);log.append((s.n,r[0][0].astype(np.float32)));return r
R.s,R.p=Tap(R.s,'big'),Tap(R.p,'small')
if R.w3:R.w3=Tap(R.w3,'third')
f=open('/tmp/claude-0/sameread.bin','wb');J=[];pos=0
for s in sys.argv[4].split(','):
    T=pq.read_table(f'data/test/{s}.parquet')['png'].to_pylist()
    for b in random.Random(6).sample(T,min(int(sys.argv[3]),len(T))):
        im=cv2.imdecode(np.frombuffer(b,np.uint8),0);log.clear();h,w=im.shape
        if w*48<40*h:continue
        t,c,W=R(im);W_=max(8,min(2400,round(w*48/h)));e=dict(W=W_,text=t,un=[W[i][0] for i in sorted(getattr(R,'doubt',()))] if t else [])
        for n,a in log:e[n]=[pos,*a.shape];f.write(a.tobytes());pos+=a.size
        J.append(e)
f.close();json.dump(J,open('/tmp/claude-0/sameread.json','w'))
print(subprocess.run(['node','web/sameread.js'],capture_output=True,text=True))if 0 else subprocess.run(['node','web/sameread.js'])
