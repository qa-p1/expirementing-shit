"""hard exam, part 1: how does a reader do on full handwritten pages and on handwritten numbers? usage: hard.py ONNX SET PART PARTS N | hard.py --sum NAME"""
import sys,os,json,zipfile,random,glob,re;sys.path.insert(0,'src');from rapidfuzz.distance import Levenshtein as L;from common import norm
if sys.argv[1]=='--sum':
    for s in('pages_hi','pages_en','pages_messy','words_en','numbers'):
        R=[x for f in glob.glob(f'out/hard_{sys.argv[2]}_{s}_*.json') for x in json.load(open(f))]
        if not R: continue
        if s[:5]=='pages':                                           # fair marking: a page number above the text is not on the answer sheet, and some sheets belong to other pages
            def head(a,b): c=[0]+[m.end() for m in re.finditer(' ',a[:90])];return min((a[i:] for i in c),key=lambda q:L.distance(q,b))
            R=[(head(a,b),b) for a,b in R];n0=len(R);R=[(a,b) for a,b in R if L.normalized_distance(a,b)<.6];n0-len(R) and print('   sheets of other pages left out:',n0-len(R))
        e=[L.distance(a,b)/max(1,len(b)) for a,b in R];n=sum(len(b) for _,b in R);d=sum(L.distance(a,b) for a,b in R);w=sum(L.distance(a.split(),b.split()) for a,b in R)/sum(len(b.split()) for _,b in R)
        print(f'{sys.argv[2]:9} {s:9} {len(R):5} items | letters wrong {100*d/n:5.1f}% | words wrong {100*w:5.1f}% | perfect {100*sum(a==b for a,b in R)/len(R):5.1f}% | middle item {100*sorted(e)[len(e)//2]:.1f}%, over 20% wrong: {sum(x>.2 for x in e)}')
    sys.exit()
import cv2,numpy as np;from minipini import *
o,s,a,p,N=sys.argv[1],sys.argv[2],int(sys.argv[3]),int(sys.argv[4]),int(sys.argv[5]);O=[];cl=lambda t:' '.join(norm(t).split())
if s=='numbers':
    from shard import Reader as SR;r=Reader(o,None,1);Q=[SR(f'data/hold6/nist_{k}') for k in range(4)];rn=random.Random(7);I=[(k:=rn.randrange(4),rn.randrange(len(Q[k].t))) for _ in range(N)][a::p]
    for k,i in I: O.append((r(Q[k].img(i))[0].strip(),Q[k].t[i]))
elif s=='words_en':
    r=Reader(o,None,1);z=zipfile.ZipFile('data/raw/iiit/w24_en_train.zip');T=[l.split('\t') for l in z.read('Word_Level_Training_Set/train.txt').decode('utf8').split('\n') if '\t' in l]
    for f,t in random.Random(7).sample(T,N)[a::p]: im=cv2.imdecode(np.frombuffer(z.read('Word_Level_Training_Set/'+f),np.uint8),0);O.append((cl(r(im)[0]),cl(t)))
else:
    M=MiniPini(o,threads=1);q=s[6:];A=list(sys.argv);sys.argv=['pages2lines.py',q,'0','0'];src=open('src/pages2lines.py',encoding='utf8').read();ns={}
    exec(src[:src.index("X=f'data/exam_")].replace("from shard import Writer;",""),ns);z=ns['z'];T=json.load(open(f'data/exam_{q}.json'))[:N]
    for f in T[a::p]:
        im=cv2.imdecode(np.frombuffer(z.read(f[:-3]+'jpg'),np.uint8),1);t=re.sub(r' (?=[।,.;:?!)])','',cl(z.read(f).decode('utf8','replace')));g=re.sub(r' (?=[।,.;:?!)])','',cl(' '.join(M.scan(im)['lines'])));O.append((g,t))
json.dump(O,open(f"out/hard_{os.path.basename(o)[:-5]}_{s}_{a}.json",'w'),ensure_ascii=False)
