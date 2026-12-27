"""CVL (311 writers): labels lack punctuation, so it is voted back in from what the model reads across all writers of the same passage.
usage: cvl.py read PART PARTS | cvl.py make OUT"""
import sys,re,os,glob,json,random,collections;sys.path.insert(0,'src');import numpy as np,cv2;from common import norm;cv2.setNumThreads(1)
D='data/raw/cvl/cvl-database-1-1/';G=collections.defaultdict(dict)
for l in open('logs/cvl.lst'):
    m=re.search(r'(testset|trainset)/words/(\d{4})/\d{4}-(\d+)-(\d+)-(\d+)-(.+)\.tif$',l.strip())
    if m: s,w,p,n,k,t=m.groups();G[(s,w,int(p),int(n))][int(k)]=t
K=sorted(k for k in G if k[2]!=6);path=lambda k:f'{D}{k[0]}/lines/{k[1]}/{k[1]}-{k[2]}-{k[3]}.tif';words=lambda k:[norm(G[k][i]) for i in sorted(G[k])]
if sys.argv[1]=='read':
    from ourrec import Our;r=Our('exp/s1b.onnx',1);a,b=int(sys.argv[2]),int(sys.argv[3]);o={}
    for k in K[a::b]:
        im=cv2.imread(path(k),0)
        if im is not None: o['|'.join(map(str,k))]=r(im)[0]
    json.dump(o,open(f'exp/cvl_{a}.json','w'),ensure_ascii=False);print('READ',len(o));sys.exit()
from rapidfuzz.distance import Levenshtein as L;from shard import Writer
P={};[P.update(json.load(open(f))) for f in glob.glob('exp/cvl_?.json')];V=collections.defaultdict(collections.Counter);pun=lambda s:''.join(c for c in s if c in ',.;:-!?')
def spans(w,p):
    """punctuation the model read right after each word"""
    a=' '.join(w);e=[0]*(len(a)+1);src=list(p);ops=L.opcodes(a,p);out=[];pos=0
    m=np.zeros(len(a)+1,int)
    for o in ops:
        for i in range(o.src_start,o.src_end): m[i]=o.dest_start+min(i-o.src_start,max(0,o.dest_end-o.dest_start-1))
    m[len(a)]=len(p)
    for x in w:
        i=pos+len(x)-1;j=m[i]+1;nx=pos+len(x)+1;q=p[j:m[nx]] if nx<=len(a) else p[j:];out.append(pun(q)[:1]);pos+=len(x)+1
    return out
ctx=lambda w,i:(w[i-1] if i else '^',w[i],w[i+1] if i+1<len(w) else '$')
page=collections.defaultdict(list);[page[k[:3]].append(k) for k in K];seq={}
for pg,ks in page.items():
    ks.sort(key=lambda k:k[3]);al=[(k,i,w) for k in ks for i,w in enumerate(words(k))]
    for n,(k,i,w) in enumerate(al): seq[(k,i)]=(pg[2],al[n-1][2] if n else '^',w,al[n+1][2] if n+1<len(al) else '$')
for k in K:
    p=P.get('|'.join(map(str,k)));w=words(k)
    if not p or not w or L.normalized_distance(' '.join(w).lower(),re.sub(r'[,.;:!?-]','',p).lower())>.35: continue
    for i,q in enumerate(spans(w,norm(p))): V[seq[(k,i)]][q]+=1
def mark(c):
    c=V.get(c)
    if not c or sum(c.values())<12: return None
    q,n=c.most_common(1)[0];s=sum(c.values())-c[''];return '' if s<.42*sum(c.values()) else max((x for x in c.items() if x[0]),key=lambda x:x[1])[0]
print('passage sample:',' '.join(w+(mark(seq[(k,i)]) or '') for k in page[('testset','0052',1)] for i,w in enumerate(words(k))))
R=random.Random(3);np.random.seed(3);W=Writer(sys.argv[2]);CH=set(open('data/charset.txt',encoding='utf8').read().rstrip('\n'));skip=0
def paper(h,w):
    b=R.uniform(90,250);z=np.full((h,w),b,np.float32)*(1+R.uniform(-.14,.14)*np.linspace(-1,1,w)[None])
    if R.random()<.5: z+=cv2.GaussianBlur(np.random.normal(0,R.uniform(4,20),(h,w)).astype(np.float32),(0,0),R.uniform(.8,3))
    if R.random()<.35:
        for y in range(int(h*R.uniform(.7,.95)),0,-max(24,int(h*R.uniform(.55,1.1)))): cv2.line(z,(0,y),(w,y+R.randint(-3,3)),b*R.uniform(.62,.9),R.randint(1,2))
    return z
for k in K:
    im=cv2.imread(path(k),0);w=words(k);p=P.get('|'.join(map(str,k)))
    if im is None or not w or not p or any(x.lower() in ('universe','operating','whirlwind') or 'universe' in x.lower() for x in w): continue
    M=[mark(seq[(k,i)]) for i in range(len(w))]
    if None in M or L.normalized_distance(' '.join(w).lower(),re.sub(r'[,.;:!?-]','',p).lower())>.45: skip+=1;continue
    t=norm(''.join(x+(' - ' if q=='-' else q+' ') for x,q in zip(w,M))).strip()
    if not set(t)<=CH: skip+=1;continue
    if im.shape[0]>96: im=cv2.resize(im,None,fx=96/im.shape[0],fy=96/im.shape[0],interpolation=cv2.INTER_AREA)
    for c in range(3):
        z=im.astype(np.float32)/255;z=1-(1-z)*R.uniform(.8,1.5) if c else z;z=np.clip(z,0,1);o=z*paper(*z.shape) if c else z*255
        if c and R.random()<.6: o=cv2.GaussianBlur(o,(0,0),R.uniform(.3,1.1))+np.random.normal(0,R.uniform(.5,6),o.shape)
        W.add(np.clip(o,0,255).astype(np.uint8),t,'hand_en',R.randint(72,92))
print('CVL',W.close(),'skipped lines',skip)
