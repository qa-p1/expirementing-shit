"""GoBo words (40 writers) -> single words and lines rebuilt from neighbouring words of the same writer, set on one baseline"""
import sys,glob,os,random;sys.path.insert(0,'src');import numpy as np,cv2;from shard import Writer;from common import norm
R=random.Random(1);np.random.seed(1);W=Writer(sys.argv[1]);CH=set(open('data/charset.txt',encoding='utf8').read().rstrip('\n'));D='data/raw/gobo/GoBo_v1-0/words/';ns=nl=0
def base(t,h): u=.75*any(c.isupper() or c.isdigit() or c in "bdfhklt'\"!?()" for c in t);d=.6*any(c in 'gjpqy' for c in t);p=h/(1+u+d);return h-d*p     # y of the writing line inside a tight crop
def line(G):
    gap=np.median([g[0].shape[0] for g in G])*R.uniform(.28,.7);up=max(base(t,i.shape[0]) for i,t in G);dn=max(i.shape[0]-base(t,i.shape[0]) for i,t in G);pad=R.randint(2,8);H=int(up+dn+2*pad)+1;bg=np.median([np.percentile(i,85) for i,_ in G]);X=[];x=R.randint(3,14)
    for i,t in G: X.append(x);x+=i.shape[1]+int(gap*R.uniform(.7,1.4))
    z=np.full((H,x+R.randint(0,8)),bg,np.float32)
    for (i,t),x in zip(G,X): y=int(max(0,min(H-i.shape[0],pad+up-base(t,i.shape[0])+R.uniform(-2,2))));k=np.clip(i.astype(np.float32)*bg/max(1,np.percentile(i,85)),0,255);z[y:y+i.shape[0],x:x+i.shape[1]]=np.minimum(z[y:y+i.shape[0],x:x+i.shape[1]],k)
    z*=1+R.uniform(-.12,.12)*np.linspace(-1,1,z.shape[1])[None]
    if R.random()<.5: z*=R.uniform(.6,1)
    return np.clip(z+np.random.normal(0,R.uniform(.5,4),z.shape),0,255).astype(np.uint8)
for f in sorted(glob.glob(D+'*/*.txt')):
    w=[]
    for l in open(f,encoding='utf8',errors='ignore'):
        q=l.rstrip('\n').split(' ',2)
        if len(q)<3 or l.startswith('#') or q[1] not in('ok','rw'): continue
        p=os.path.join(os.path.dirname(f),q[0]);t=norm(q[2]).strip();im=cv2.imread(p,0) if os.path.exists(p) else None
        if im is None or not t or not set(t)<=CH or min(im.shape)<6: continue
        w.append((im,t))
    i=0
    while i<len(w):
        n=R.choice([1,2,3,4,5,6,7,8]) if 'nonwords' not in f else R.choice([1,1,2]);g=w[i:i+n];i+=n
        if len(g)==1: W.add(g[0][0],g[0][1],'hand_en',90);ns+=1
        else: W.add(line(g),' '.join(t for _,t in g),'hand_en',88);nl+=1
    for im,t in w:                                   # a second, different cut of the same words
        if R.random()<.35: W.add(im,t,'hand_en',90);ns+=1
    i=R.randint(1,3)
    while 'nonwords' not in f and i<len(w)-2: n=R.randint(3,9);g=w[i:i+n];i+=n;W.add(line(g),' '.join(t for _,t in g),'hand_en',88);nl+=1
print('gobo',W.close(),'single',ns,'lines',nl)
