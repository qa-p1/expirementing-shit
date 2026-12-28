"""every single digit glyph of a writer, read in a number of its own kind (7 -> 777): which digits are wrongly cut or unreadable? usage: bankcheck.py PART PARTS"""
import sys,random,json;sys.path.insert(0,'src');import numpy as np;from bills import *;from minipini import Reader
R=Reader('exp/s3_int8.onnx',None,1);B=load_bank('t');B.update(load_bank('x'));W=sorted(B)[int(sys.argv[1])::int(sys.argv[2])];r=random.Random(4);bad=[];n=0
for w in W:
    t='0123456789';o=[]
    for t in('8301','2765','9408','1639','5274'):
        h=Hand(r,B,w);h.wave=False;g=R((255*(1-.85*np.pad(h.line(t),8))).astype(np.uint8))[0];o+=[(c,len(g)==4 and g[i]==c) for i,c in enumerate(t)]
    for c in '0123456789':
        n+=1;q=[b for a,b in o if a==c]
        if not any(q): bad.append((w,c))
json.dump(bad,open(f'data/bank/bad_{sys.argv[1]}.part','w'));print(len(W),'writers',n,'digits never read right:',len(bad),flush=True)
