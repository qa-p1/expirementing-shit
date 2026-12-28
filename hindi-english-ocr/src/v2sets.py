"""the other new sets as training files, exam pages and exam writers kept apart. usage: v2sets.py words PART PARTS | cvl"""
import sys,json,zipfile;sys.path.insert(0,'src');import cv2,numpy as np;cv2.setNumThreads(1);from shard import Writer;from common import norm
CS=set(open('data/charset.txt',encoding='utf8').read().rstrip('\n'))
if sys.argv[1]=='words':
    a,p=int(sys.argv[2]),int(sys.argv[3]);z=zipfile.ZipFile('data/raw/iiit/w24_en_train.zip');E={x.split('/')[-1][:-4] for x in json.load(open('data/exam_en.json'))};T=[l.split('\t') for l in z.read('Word_Level_Training_Set/train.txt').decode('utf8').split('\n') if '\t' in l][a::p];W={k:Writer(f'data/hold6/iw{k}_{a}') for k in 'tx'}
    for f,t in T:
        t=norm(t).strip();m=cv2.imdecode(np.frombuffer(z.read('Word_Level_Training_Set/'+f),np.uint8),0)
        if m is None or min(m.shape)<8 or not t or not set(t)<=CS or m.shape[1]/m.shape[0]>30: continue
        W['x' if f.split('/')[-1].split('_')[0] in E else 't'].add(m,t,'word_in')
    print('words',a,{k:w.close() for k,w in W.items()},flush=True)
else:
    W={k:Writer(f'data/hold6/cvs{k}_0') for k in 'tx'}
    for s in('train','eval'):
        z=zipfile.ZipFile(f'data/raw/cvl/cvl-strings-{s}.zip')
        for f in z.namelist():
            if not f.endswith('.png'): continue
            t,w=f.split('/')[-1].split('-')[:2];m=cv2.imdecode(np.frombuffer(z.read(f),np.uint8),0)
            if m is not None and min(m.shape)>7: W['x' if w[-1]=='7' else 't'].add(m,t,'number')
    print('cvl strings',{k:w.close() for k,w in W.items()})
