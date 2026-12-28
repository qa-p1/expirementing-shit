"""pages without answers -> lines labelled by the best reader, only the ones it is sure about. usage: selfpages.py hi|en PART PARTS"""
import sys,zipfile;sys.path.insert(0,'src');import cv2,numpy as np;from minipini import *;from shard import Writer
s,a,p=sys.argv[1],int(sys.argv[2]),int(sys.argv[3]);z=zipfile.ZipFile(f'data/raw/iiit/p24_{s}_test.zip');T=sorted(x for x in z.namelist() if x.lower().endswith('jpg'))[a::p];M=MiniPini('exp/m34_int8.onnx',threads=1);W=Writer(f'data/hold6/self{s}_{a}');CS=set(open('data/charset.txt',encoding='utf8').read().rstrip('\n'));n=k=0
for i,f in enumerate(T):
    im=cv2.imdecode(np.frombuffer(z.read(f),np.uint8),1)
    if im is None: continue
    r=M.scan(im)
    for g in r['segs']:
        n+=1;w=[x[3] for x in g.words]
        if g.conf>.93 and len(g.text)>3 and (not w or min(w)>.6) and set(g.text)<=CS: W.add(crop(r['image'],g.box),g.text,'page_'+s);k+=1
    if i%50==49: print(s,a,i+1,'pages',n,'lines',k,'kept',flush=True)
W.close();print('DONE',s,a,n,k,flush=True)
