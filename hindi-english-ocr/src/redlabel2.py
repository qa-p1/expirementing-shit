"""second choice of the photo lines, with a stronger judge: the big AI's text is kept when it is fairly sure (mean log probability above -0.25) and our strongest reader finds it nearly as likely as its own reading (gap under 18). On exam lines with known answers: 2.6% wrong letters where our own reading has 3.9%"""
import sys,glob,json,os,re,random;sys.path.insert(0,'src');from shard import *;from rejudge import norm;import pyarrow.parquet as pq;import rapidfuzz.distance.Levenshtein as L
CS=set(open('data/charset.txt',encoding='utf8').read().rstrip('\n'));n=lambda s:re.sub(r'[\W_]','',s.lower());C=dict(all=0,none=0,unsure=0,far=0,odd=0,numbers=0,kept=0,taught=0,both=0);W=Writer('data/shards/red_00');k=0;X=[]
for f in sorted(glob.glob('data/lines/max_*.json')):
    B=json.load(open(f));A=json.load(open(f.replace('max_','ans_')));T=pq.read_table(f.replace('max_','ask_').replace('.json','.parquet')).to_pydict()
    for i,((t,c,lo),b) in enumerate(zip(A,B)):
        C['all']+=1;t=norm(t or '')
        if b is None or b[1] is None:C['none']+=1;continue
        g,lg,lt=b[0],b[1],b[2];im=None
        if c is None or not t or t.startswith('ERR') or lt is None:C['unsure']+=1;continue
        if re.search(r'\$\$|\\|\[|\]|_|\^|<|```',t) and not re.search(r'\[|\]|<|_',g) or any(x not in CS for x in t):C['odd']+=1;continue
        same=n(t)==n(g) and n(t)
        if not(same or (c>-.25 and lg-lt<18)):C['far' if c>-.25 else 'unsure']+=1;continue
        if not n(t):C['odd']+=1;continue
        if sum(x.isdigit() for x in t)>.4*len(t.replace(' ','')) and t.replace(' ','').lower()!=g.replace(' ','').lower():C['numbers']+=1;continue
        im=cv2.imdecode(np.frombuffer(T['png'][i],np.uint8),0);w=im.shape[1]*48/im.shape[0]
        if w/len(t)<5 or w>1600:C['far']+=1;continue
        W.add(im,t,'real_hand');C['kept']+=1;C['both']+=bool(same);C['taught']+=n(t)!=n(g);len(X)<6000 and X.append((t,g,round(c,2),round(lg-lt,1)))
        if len(W.t)>=20000:W.close();k+=1;W=Writer(f'data/shards/red_{k:02d}')
W.close();print(C)
for x in random.Random(4).sample([x for x in X if n(x[0])!=n(x[1])],24):print(x[2],x[3],'|',x[0][:80],'|',x[1][:80])
