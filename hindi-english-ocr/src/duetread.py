"""labels that came back + our own reader as a second opinion. usage: duetread.py OUT.json"""
import sys,json,gzip,glob,re,random;sys.path.insert(0,'src');import cv2,numpy as np;from multiprocessing import Pool
P='/home/user/mini-pini-labels/';nz=lambda s:re.sub(r'[\W_]','',s.lower())
def init():
    global R;cv2.setNumThreads(1);from minipini import Reader;R=Reader('exp/n_best.onnx','exp/words.bin',1,partner='exp/n_fast.onnx')
def one(b):return R(cv2.imdecode(np.frombuffer(b,np.uint8),0))[0]
if __name__=='__main__':
    S=json.load(gzip.open(P+'pack/index.json.gz'))['sheets'];H=json.load(gzip.open(P+'pack/hints.json.gz'));X=[]
    for f in sorted(glob.glob(P+'answers/s*.txt')):
        s=int(f[-8:-4])
        for l in open(f,encoding='utf8'):
            m=re.match(r'\s*(\d+)\s*\|\s*(ok|\?|x)\s*\|(.*)$',l.rstrip('\n'))
            if m:n=int(m[1]);p=S[s-1][1][n-1];h=open(P+'pack/'+p[0],'rb');h.seek(p[1]);X.append(dict(s=s,n=n,kind=S[s-1][0],mark=m[2],text=m[3].strip(),hints=H[s-1][n-1],img=h.read(p[2])))
    with Pool(4,init) as q:M=q.map(one,[x['img'] for x in X],8)
    for x,m in zip(X,M):x['mini']=m;x['agree']=bool(nz(x['text'])) and nz(x['text']) in {nz(m),*map(nz,x['hints'])};del x['img']
    json.dump(X,open(sys.argv[1],'w'),ensure_ascii=False)
    for k in('office','photo','hindi'):
        for g in('ok','?'):Y=[x for x in X if x['kind']==k and x['mark']==g];print(k,g,len(Y),'another reader agrees:',sum(x['agree'] for x in Y))
