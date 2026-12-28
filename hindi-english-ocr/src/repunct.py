"""word pictures whose answer leaves out a comma or full stop that is plainly there: put it back; drop pictures the reader finds to be another word altogether. usage: repunct.py NAME"""
import sys,os;sys.path.insert(0,'src');from shard import Reader as SR,Writer,pad;from minipini import Reader;from rapidfuzz.distance import Levenshtein as L;import re
n=sys.argv[1];q=SR('data/hold6/'+n);R=Reader('exp/s3_int8.onnx',None,1);W=Writer('data/hold6/'+n.replace('iw','inw'));E=re.compile(r'^\W+|\W+$');c=dict(same=0,punct=0,kept=0,dropped=0)
for i,t in enumerate(q.t):
    m=q.img(i);g=R(pad(m))[0].strip()
    if g==t: c['same']+=1
    elif g and any(x.isalnum() for x in t) and E.sub('',g).lower()==E.sub('',t).lower():                      # same word, the reading has the marks
        a,b=re.match(r'^\W*',g)[0],re.search(r'\W*$',g)[0];core=E.sub('',t);t=(a if a in('"','(',"'") else '')+core+(b if b in(',','.',';',':','?','!',')','"',"'",'),',').','",','".',"'s") else '');c['punct']+=1
    elif L.normalized_distance(E.sub('',g).lower(),E.sub('',t).lower())>.7 and len(t)>3 or not any(x.isalnum() for x in t): c['dropped']+=1;continue
    else: c['kept']+=1
    W.add(m,t,q.k[i])
print(n,c,W.close(),flush=True)
