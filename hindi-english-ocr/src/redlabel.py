"""teacher answers -> training lines. Kept only when the teacher is sure and its text is not far from what our own reader sees (so nothing invented gets in). usage: redlabel.py [show]"""
import sys,glob,json,os,re,unicodedata,random;sys.path.insert(0,'src');from shard import *;import pyarrow.parquet as pq;import rapidfuzz.distance.Levenshtein as L
CS=set(open('data/charset.txt',encoding='utf8').read().rstrip('\n'));M=str.maketrans({'“':'"','”':'"','„':'"','’':"'",'‘':"'",'´':"'",'`':"'",'–':'-','—':'-','−':'-','‐':'-','‑':'-','…':'...','\u00a0':' ','⋅':'·','∙':'•','●':'•','⇒':'→','➔':'→','✓':'✓'})
n=lambda s:re.sub(r'[\W_]','',s.lower());C=dict(all=0,unsure=0,far=0,odd=0,marks=0,kept=0,taught=0);W=Writer('data/shards/red_00');k=0;X=[];per=5e4
for f in sorted(glob.glob('data/lines/ans_*.json')):
    A=json.load(open(f));T=pq.read_table(f.replace('ans_','ask_').replace('.json','.parquet')).to_pydict()
    for i,(t,c,lo) in enumerate(A):
        C['all']+=1;t=' '.join(unicodedata.normalize('NFC',t.translate(M)).split());g=T['fast'][i]
        if c is None or not t or t.startswith('ERR'):C['unsure']+=1;continue
        a,b=n(t),n(g);d=L.normalized_distance(a,b) if a or b else 1
        if not(c>-.1 or (c>-.25 and d<=.04)):C['unsure']+=1;continue
        if re.search(r'\$\$|\\|\[|\]|_|\^|<|```',t) and not re.search(r'\[|\]|<|_',g) or any(x not in CS for x in t):C['odd']+=1;continue
        if d>(.5 if c>-.04 else .4) or abs(len(a)-len(b))>max(3,.35*max(len(a),len(b))):C['far']+=1;continue
        if not a:C['marks']+=1;continue
        if sum(x.isdigit() for x in t)>.4*len(t.replace(' ','')) and t.replace(' ','').lower()!=g.replace(' ','').lower():C['marks']+=1;continue      # numbers cannot be guessed from context: both readers must agree
        im=cv2.imdecode(np.frombuffer(T['png'][i],np.uint8),0);w=im.shape[1]*48/im.shape[0]
        if w/len(t)<5 or w>1600:C['far']+=1;continue
        W.add(im,t,'real_hand');C['kept']+=1;C['taught']+=t!=g
        if len(X)<4000:X.append((t,g,c))
        if len(W.t)>=20000:W.close();k+=1;W=Writer(f'data/shards/red_{k:02d}')
W.close();print(C)
if len(sys.argv)>1:
    for t,g,c in random.Random(4).sample([x for x in X if n(x[0])!=n(x[1])],30):print(round(c,3),'|',t[:75],'|',g[:75])
