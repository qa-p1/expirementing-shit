"""IAM On-Line: draw real recorded pen movements as ink on paper, with many pens and papers. usage: ink.py OUT PART PARTS [copies]"""
import sys,glob,re,os,random;sys.path.insert(0,'src');import numpy as np,cv2;from shard import Writer;from common import norm;import xml.etree.ElementTree as ET
out,a,b=sys.argv[1],int(sys.argv[2]),int(sys.argv[3]);C=int(sys.argv[4]) if len(sys.argv)>4 else 4;R=random.Random(a);np.random.seed(a);cv2.setNumThreads(1);W=Writer(out);CH=set(open('data/charset.txt',encoding='utf8').read().rstrip('\n'));D='data/raw/iamon'
def paper(h,w):
    b=R.choice([R.uniform(225,252),R.uniform(150,225),R.uniform(95,160)]);z=np.full((h,w),b,np.float32);x=np.linspace(-1,1,w)[None];y=np.linspace(-1,1,h)[:,None];z*=1+R.uniform(-.14,.14)*x+R.uniform(-.08,.08)*y
    if R.random()<.5: z+=cv2.GaussianBlur(np.random.normal(0,R.uniform(4,22),(h,w)).astype(np.float32),(0,0),R.uniform(.8,3))
    if R.random()<.38:
        for yy in range(int(h*R.uniform(.7,.9)),0,-max(24,int(h*R.uniform(.55,1.1)))): cv2.line(z,(0,yy),(w,yy+R.randint(-3,3)),b*R.uniform(.62,.9),R.randint(1,2))
        if R.random()<.3:
            for xx in range(R.randint(0,40),w,R.randint(34,60)): cv2.line(z,(xx,0),(xx,h),b*R.uniform(.75,.93),1)
    return z
def draw(S):
    P=np.concatenate(S);x0,y0=P.min(0);x1,y1=P.max(0);H=R.randint(64,110);lo,hi=np.percentile(P[:,1],[4,96]);k=H*.62/max(60.,hi-lo);sh=R.uniform(-.28,.28) if R.random()<.5 else 0;t=np.radians(R.uniform(-1.4,1.4));Q=[]
    for s in S:
        s=(s-[x0,(lo+hi)/2])*[k*R.uniform(.995,1.005),k];s=np.stack([s[:,0]-sh*s[:,1],s[:,1]],1);s=s@np.array([[np.cos(t),np.sin(t)],[-np.sin(t),np.cos(t)]]);Q.append(s)
    P=np.concatenate(Q);l,u=P.min(0);r,d=P.max(0);m=[R.randint(3,16) for _ in range(4)];w,h=int(r-l+m[0]+m[1]),int(max(H*.8,min(d-u,H*1.5))+m[2]+m[3])
    if w>40*h or w<8: return None
    ss=3;I=np.zeros((h*ss,w*ss),np.float32);pw=R.choice([R.uniform(1.6,3.2),R.uniform(2.6,5.2)])*H/90*ss
    for s in Q:
        s=((s-[l,u]+[m[0],m[2]])*ss);v=np.r_[np.linalg.norm(np.diff(s,axis=0),axis=1),0] if len(s)>1 else np.zeros(1)
        if len(s)==1 or v.sum()<2: cv2.circle(I,tuple(int(z) for z in s[0]),max(1,int(pw*.7)),1.,-1,cv2.LINE_AA);continue
        g=np.clip(1.25-v/(np.median(v[v>0])*5+1e-6),.62,1.2)
        for i in range(len(s)-1): cv2.line(I,tuple(np.int32(s[i]*8)),tuple(np.int32(s[i+1]*8)),1.,max(1,int(round(pw*g[i]))),cv2.LINE_AA,3)
    I=cv2.resize(I,(w,h),interpolation=cv2.INTER_AREA)
    if R.random()<.35: I*=1-.55*np.clip(cv2.GaussianBlur(np.random.normal(0,1,(h,w)).astype(np.float32),(0,0),R.uniform(.7,1.6))*R.uniform(.6,1.8),0,1)
    z=paper(h,w);ink=z.mean()*R.choice([R.uniform(.05,.3),R.uniform(.3,.62)]);o=z*(1-I)+ink*I;o=cv2.GaussianBlur(o,(0,0),R.uniform(.35,1.25))+np.random.normal(0,R.uniform(.5,6),(h,w));o=np.clip(o,0,255).astype(np.uint8)
    return cv2.imdecode(cv2.imencode('.jpg',o,[1,R.randint(45,92)])[1],0) if R.random()<.5 else o
bad=0
for f in sorted(glob.glob(D+'/ascii/*/*/*.txt'))[a::b]:
    s=open(f,encoding='utf8',errors='ignore').read()
    if 'CSR:' not in s: bad+=1;continue
    T=[l.strip() for l in s.split('CSR:')[1].strip().split('\n')];n=os.path.basename(f)[:-4];X=sorted(glob.glob(f'{D}/lineStrokes/{n[:3]}/{n[:7]}/{n}-*.xml'))
    if len(X)!=len(T): bad+=1;continue
    for x,t in zip(X,T):
        t=re.sub(r"\s+([.,;:!?])",r'\1',norm(t))
        if not t or not set(t)<=CH or '%%' in t: continue
        S=[np.float32([[int(p.get('x')),int(p.get('y'))] for p in s]) for s in ET.parse(x).getroot().find('StrokeSet')]
        for _ in range(C):
            im=draw(S)
            if im is not None: W.add(im,t,'hand_en',R.randint(70,92))
print(out,W.close(),'bad forms',bad,flush=True)
