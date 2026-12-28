"""ICDAR 2024 Hindi word pictures with answers (many writers, phone photos) -> training words; words from the 300 exam pages stay out"""
import sys,zipfile,json,unicodedata,random;sys.path.insert(0,'src');from shard import *;from ourrec import Our;import rapidfuzz.distance.Levenshtein as L
from concurrent.futures import ProcessPoolExecutor
F='data/raw/hiword/w24_hi_train.zip';ex={x.split('/')[-1].split('.')[0] for x in json.load(open('data/exam_hi.json'))};CS=set(open('data/charset.txt',encoding='utf8').read().rstrip('\n'))
PU=' ,.।:;!?"\'()-'
def put(t,g,g2):
    """the answers leave out visible commas and full stops: put them back when two readers see the same mark at the same end"""
    e=lambda s:s[len(s.rstrip(PU)):].strip();b=lambda s:s[:len(s)-len(s.lstrip(PU))].strip()
    if not t.strip(PU):return t
    if not e(t) and e(g) and e(g)==e(g2):t+=e(g)
    if not b(t) and b(g) and b(g)==b(g2):t=b(g)+t
    return t
def run(a):
    k,T=a;cv2.setNumThreads(1);z=zipfile.ZipFile(F);r=Our('exp/s4_int8.onnx',1);r2=Our('exp/v2c_int8.onnx',1);pu=0;W=Writer(f'data/shards/hw24_{k}');n=bad=cs=0
    for f,t in T:
        t=unicodedata.normalize('NFC',t.strip());n+=1
        if not t or any(c not in CS for c in t):cs+=1;continue
        im=cv2.imdecode(np.frombuffer(z.read('Word_Level_Training_Set/'+f),np.uint8),0)
        if im is None or min(im.shape)<8:continue
        im=fit(im);g=r(im)[0]
        if L.normalized_distance(g,t)>.7 and len(t)>1:bad+=1;continue
        if g and (g[-1] in PU or g[0] in PU) and not(t[-1] in PU and t[0] in PU):
            q=put(t,g,r2(im)[0]);pu+=q!=t;t=q
        W.add(im,t,'word_hi')
    return k,n,cs,bad,'marks put back',pu,W.close()
if __name__=='__main__':
    T=[l.split('\t') for l in zipfile.ZipFile(F).read('Word_Level_Training_Set/train.txt').decode('utf8').split('\n') if '\t' in l];T=[x for x in T if x[0].split('/')[-1].split('_')[0] not in ex];T.sort(key=lambda x:(x[0].split('/')[-1].split('_')[0],int(x[0].split('_')[-1][:-4])));print(len(T),'words',len({x[0].split('_')[0] for x in T}),'pages',flush=True);n=len(T)//3+1
    with ProcessPoolExecutor(3) as e:
        for x in e.map(run,[(k,T[k*n:k*n+n]) for k in range(3)]):print(x,flush=True)
