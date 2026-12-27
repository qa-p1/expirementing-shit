import sys; sys.path.insert(0,'src')
from common import *; import onnxruntime as ort,json,time
class Rec:
    def __init__(s,path,chars,threads=2):
        o=ort.SessionOptions(); o.log_severity_level=4; o.intra_op_num_threads=threads; s.s=ort.InferenceSession(path,o); s.c=['']+chars+[' ']; s.i=s.s.get_inputs()[0].name
    def prep(s,im,h=48):
        w=max(16,int(np.ceil(im.shape[1]*h/im.shape[0]))); w=min(w,3200); im=cv2.resize(im,(w,h)); x=(im.astype(np.float32)/255-.5)/.5; return np.pad(x,((0,0),(0,(-w)%8),(0,0))).transpose(2,0,1)
    def __call__(s,im):
        p=s.s.run(None,{s.i:s.prep(im)[None]})[0][0]; k=p.argmax(1); c=[]; q=[]
        for t,a in enumerate(k):
            if a and (t==0 or a!=k[t-1]): c.append(s.c[a] if a<len(s.c) else ''); q.append(p[t,a])
        return ''.join(c),float(np.mean(q)) if q else 0.
def hub(m): return Rec(f'models/{m}/inference.onnx',yaml.safe_load(open(f'models/{m}/inference.yml'))['PostProcess']['character_dict'])
if __name__=='__main__':
    m,name,n=sys.argv[1],sys.argv[2],int(sys.argv[3]); r=hub(m); P,G=load(name); P,G=P[:n],G[:n]; t=time.time()
    out=[r(cv2.imdecode(np.frombuffer(b,np.uint8),1))[0] for b in P]; json.dump(out,open(f'out/{m}_{name}.json','w'),ensure_ascii=False); print(m,name,score(out,G),round(1000*(time.time()-t)/n),'ms/img',flush=True)
