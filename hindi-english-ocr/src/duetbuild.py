"""labels that came back -> training shards and four tests with writers that never stand in the training. usage: duetbuild.py"""
import sys,random,re,json,glob,gzip,collections;sys.path.insert(0,'src');import cv2,numpy as np,pyarrow as pa,pyarrow.parquet as pq;from labelscore import *;from shard import Writer;import rapidfuzz.distance.Levenshtein as L
CS=set(open('data/charset.txt',encoding='utf8').read().rstrip('\n'));J={k:v for f in glob.glob('data/office/judge_*.json') for k,v in json.load(open(f)).items()};PG=json.load(gzip.open('data/office/pages.json.gz'));r=random.Random(21)
f=collections.Counter()
for l in open('data/hi.txt',encoding='utf8'):f.update(re.findall(r'[\u0900-\u097f]+',l))
V={w for w,c in f.items() if c>=4 and len(w)>1};MAP={'—':'-','–':'-','−':'-','·':'•' if '•' in CS else '-','“':'"','”':'"','‘':"'",'’':"'",'′':"'",'…':'...','×':'×' if '×' in CS else 'x','\u200c':'','\u200d':''}
def clean(t):t=''.join(c if c in CS else MAP.get(c,c) for c in t);return re.sub(r' +',' ',t).strip()
C=collections.defaultdict(collections.Counter);G=[]
for x in load():
    c=C[x['kind']];c['all']+=1
    if x['known'] or x['mark']=='x' or not nz(x['text']):c['check line or left out']+=1;continue
    t=clean(x['text']);m=J.get(f"{x['s']}.{x['n']}");R=[h for h in x['hints']+([m] if m else []) if h];x['agree']=nz(t) in {nz(h) for h in R};p=S[x['s']-1][1][x['n']-1]
    if any(a not in CS for a in t):c['odd sign']+=1;continue
    if p[3]*48/p[4]/len(t)<5 or p[3]*48/p[4]>1600:c['too narrow or too long']+=1;continue
    if not x['agree']:
        if x['mark']=='?':c['unsure, nobody agrees']+=1;continue
        if x['kind']=='hindi':
            w=re.findall(r'[\u0900-\u097f]+',t);d=min([L.distance(nz(t),nz(h)) for h in R] or [9])
            if not(w and all(q in V for q in w) and d<=(1 if len(nz(t))<6 else 2)):c['Hindi word, nobody close']+=1;continue
    c['kept']+=1;G.append(dict(x,text=t,p=p,page=PG[x['s']-1][x['n']-1]))
for k,c in C.items():print(k,dict(c),f"{c['kept']/c['all']:.0%}")
json.dump([dict(s=x['s'],n=x['n'],kind=x['kind'],text=x['text'],page=x['page'],mark=x['mark'],agree=x['agree']) for x in G],open('data/office/kept.json','w'),ensure_ascii=False)
B={f:open(f,'rb').read() for f in glob.glob(P+'pack/*.bin')};img=lambda x:cv2.imdecode(np.frombuffer(B[P+'pack/'+x['p'][0]][x['p'][1]:x['p'][1]+x['p'][2]],np.uint8),0)
W=Writer('data/shards/op_00');k=0;n=collections.Counter()
for kd,want in(('office',400),('photo',350),('hindi',400),('line_hi',300),('line_en',0)):
    A=[x for x in G if x['kind']==kd];pages=sorted({x['page'] for x in A});r.shuffle(pages);by=collections.defaultdict(list)
    for x in A:by[x['page']].append(x)
    te=set();T=[]
    for q in pages:
        if len(T)>=want:break
        te.add(q);T+=[x for x in by[q] if x['mark']=='ok']
    if T:pq.write_table(pa.table(dict(png=[cv2.imencode('.png',img(x))[1].tobytes() for x in T],text=[x['text'] for x in T])),f'data/test/nw_{kd}.parquet')
    A=[x for x in A if x['page'] not in te];r.shuffle(A);print(kd,'test',len(T),'lines from',len(te),'pages; training',len(A),'from',len(pages)-len(te))
    for x in A:
        W.add(img(x),x['text'],'op_'+kd);n[kd]+=1
        if len(W.t)>=16000:W.close();k+=1;W=Writer(f'data/shards/op_{k:02d}')
W.close();print(dict(n),sum(n.values()))
