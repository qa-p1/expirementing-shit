"""ink maps of single words by Indian writers, for item names. exam pages and the Hindi test set only go to the exam bank"""
import sys,json,zipfile,random,pickle,glob,re;sys.path.insert(0,'src');import cv2,numpy as np;cv2.setNumThreads(1);from bank import ink;from shard import Reader,fit;from common import norm
def ok(a): return .03<(a>.4).mean()<.4
def pack(a): c=np.where((a>.35).sum(0)>0)[0];return (a[:,max(0,c[0]-2):c[-1]+3]*255).astype(np.uint8)
if 'hi' not in sys.argv:
    z=zipfile.ZipFile('data/raw/iiit/w24_en_train.zip');E={x.split('/')[-1][:-4] for x in json.load(open('data/exam_en.json'))};T=[l.split('\t') for l in z.read('Word_Level_Training_Set/train.txt').decode('utf8').split('\n') if '\t' in l];T=[(f,t.strip()) for f,t in T if re.fullmatch(r"[A-Za-z]{2,12}",t.strip())]
    random.Random(1).shuffle(T);O={'t':[],'x':[]};N={'t':9000,'x':700}
    for f,t in T:
        k='x' if f.split('/')[-1].split('_')[0] in E else 't'
        if len(O[k])>=N[k]: continue
        m=cv2.imdecode(np.frombuffer(z.read('Word_Level_Training_Set/'+f),np.uint8),0)
        if m is None or m.shape[0]<20: continue
        a=ink(fit(m))
        if ok(a): O[k].append((t,pack(a)))
    for k in O: pickle.dump(O[k],open(f'data/bank/words_en_{k}.pkl','wb'));print('English',k,len(O[k]))
H=[Reader(f[:-4]) for f in sorted(glob.glob('data/shards/hiw_*.npz'))];r=random.Random(1);o=[]
C=[(q,i) for q in H for i,t in enumerate(q.t) if re.fullmatch('[\u0900-\u0963]{2,12}',t)];r.shuffle(C);print('Hindi single words',len(C),flush=True)
for q,i in C[:12000]:
    a=ink(q.img(i));ok(a) and o.append((q.t[i],pack(a)))
    if len(o)>=9000: break
pickle.dump(o,open('data/bank/words_hi_t.pkl','wb'))
import pyarrow.parquet as pq;q=pq.read_table('data/raw/hiw_test.parquet');print(q.schema.names,q.num_rows);c=[n for n in q.schema.names if n in('text','label','transcription')][0];im=[n for n in q.schema.names if n!=c][0];o=[]
S=r.sample(range(q.num_rows),1500);Q=dict(zip(S,q[im].take(S).to_pylist()));L=dict(zip(S,q[c].take(S).to_pylist()))
for i in S:
    b=Q[i];b=b['bytes'] if isinstance(b,dict) else b;m=cv2.imdecode(np.frombuffer(b,np.uint8),0);t=norm(L[i])
    if m is None or not re.fullmatch('[\u0900-\u0963]{2,12}',t): continue
    a=ink(fit(m));ok(a) and o.append((t,pack(a)))
pickle.dump(o[:700],open('data/bank/words_hi_x.pkl','wb'));print('Hindi exam words',len(o[:700]))
