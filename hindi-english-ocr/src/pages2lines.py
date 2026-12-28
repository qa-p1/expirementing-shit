"""full handwritten pages with their text -> labelled lines. The scanner cuts and reads the lines, the reading is lined up with the true text, and each line gets the true words it matches.
usage: pages2lines.py hi|en PART PARTS [LIMIT]     exam pages (data/exam_LANG.json) are never touched, unless a 5th argument asks for them to watch a training run"""
import sys,os,json,zipfile,random;sys.path.insert(0,'src');import cv2,numpy as np;from minipini import *;from shard import Writer;from common import norm;from rapidfuzz.distance import Levenshtein as L
s,a,p=sys.argv[1],int(sys.argv[2]),int(sys.argv[3]);lim=int(sys.argv[4]) if len(sys.argv)>4 else 10**9;
class Folder:                                                          # messy student notes: '#' in the text marks a crossed-out word, which should not be read
    def namelist(s): return sorted('data/raw/smhd/scans/'+f[:-4]+'.txt' for f in os.listdir('data/raw/smhd/scans') if os.path.exists('data/raw/smhd/transcriptions/'+f[:-4]+'.txt'))
    def read(s,f): return open(f,'rb').read() if f.endswith('jpg') else open(f.replace('scans','transcriptions'),'rb').read().replace(b'#',b' ')
z=Folder() if s=='messy' else zipfile.ZipFile(f'data/raw/iiit/p24_{s}_train.zip');T=sorted(x for x in z.namelist() if x.endswith('.txt'));X=f'data/exam_{s}.json'
if not os.path.exists(X):
    if s=='messy': json.dump(T[-60:],open(X,'w'));print('exam pages locked 60');sys.exit()
    e=random.Random(7).sample(T,24);r=random.Random(11);rest=[t for t in T if t not in e];r.shuffle(rest);json.dump(e+rest[:276],open(X,'w'));print('exam pages locked',len(e)+276);
if p==0: sys.exit()
E=set(json.load(open(X)));EX=len(sys.argv)>5;T=[t for t in T if (t in E)==EX][a::p][:lim];M=MiniPini('exp/s3_int8.onnx',threads=1);os.makedirs('data/hold6',exist_ok=True);W=Writer(f'data/hold6/page{s}_{a}' if not EX else f'data/hold6/xpage{s}_{a}');CS=set(open('data/charset.txt',encoding='utf8').read().rstrip('\n'));c=dict(pages=0,lines=0,kept=0,wrong_sheet=0)
for f in T:
    try: im=cv2.imdecode(np.frombuffer(z.read(f[:-3]+'jpg'),np.uint8),1);t=re.sub(r' (?=[।,.;:?!)])','',' '.join(norm(z.read(f).decode('utf8')).split()))
    except Exception: continue
    if im is None or len(t)<8: continue
    r=M.scan(im);c['pages']+=1;S=[g for row in group_rows(r['segs']) for g in row];A='';sp=[]
    for g in S: sp.append((len(A),len(A)+len(g.text)));A+=g.text+' '
    if not A or L.normalized_distance(A,t)>.62: c['wrong_sheet']+=1;continue
    m=np.zeros(len(A)+1,int);
    for o in L.opcodes(A,t):
        n=o.src_end-o.src_start
        for k in range(n): m[o.src_start+k]=o.dest_start+(k*(o.dest_end-o.dest_start)//max(1,n))
        m[o.src_end]=o.dest_end
    for g,(i,j) in zip(S,sp):
        c['lines']+=1;u,v=m[i],m[j]
        if v-u<2: continue
        best=None                                              # move both ends to word borders, whichever fits the reading best
        for b in {t.rfind(' ',0,u+1)+1,(t.find(' ',max(0,u-1))+1) or u}:
            for e in {t.rfind(' ',0,v+1) if t.rfind(' ',0,v+1)>b else v,t.find(' ',v) if t.find(' ',v)>0 else len(t)}:
                q=t[b:e].strip()
                if q and abs(b-u)<=2 and abs(e-v)<=2: d=L.normalized_distance(q,g.text);best=min(best or (9,''),(d,q))
        if best and best[0]<=.42 and len(best[1])>1 and set(best[1])<=CS and (best[0]<.2 or len(best[1])>5): W.add(crop(r['image'],g.box),best[1],'page_'+s);c['kept']+=1
    if c['pages']%100==0: print(a,c,flush=True)
W.close();print('DONE',a,c,flush=True)
