"""our strongest reader looks at every photo line again: its own reading, and how likely it finds the big AI's text and Fast's text. usage: rejudge.py ONNX PART OF"""
import sys;sys.path.insert(0,'src');import json,glob,os,re,unicodedata,numpy as np,cv2,pyarrow.parquet as pq;from jury import ses,prep,greedy,ctc
M=str.maketrans({'“':'"','”':'"','„':'"','’':"'",'‘':"'",'´':"'",'`':"'",'–':'-','—':'-','−':'-','‐':'-','‑':'-','…':'...','\u00a0':' '});norm=lambda t:' '.join(unicodedata.normalize('NFC',t.translate(M)).split())
if __name__=='__main__':
    cs=['']+list(open('exp/v2c.chars.txt',encoding='utf8').read().rstrip('\n'));ix={c:i for i,c in enumerate(cs)};m=ses(sys.argv[1]);p,k=int(sys.argv[2]),int(sys.argv[3])
    for f in sorted(glob.glob('data/lines/ans_*.json'))[p::k]:
        o=f.replace('ans_','max_')
        if os.path.exists(o):continue
        A=json.load(open(f));T=pq.read_table(f.replace('ans_','ask_').replace('.json','.parquet')).to_pydict();R=[]
        for i,(t,c,lo) in enumerate(A):
            x,n=prep(cv2.imdecode(np.frombuffer(T['png'][i],np.uint8),0))
            if x.shape[-1]>1700:R.append(None);continue
            P=np.log(np.maximum(m.run(None,{'x':x})[0][0][:n],1e-7));y=greedy(P);ll=lambda s:(float(ctc(P,[ix[a] for a in s])) if s and all(a in ix for a in s) and len(s)<n else None);g=''.join(cs[a] for a in y);R.append([g,ll(g),ll(norm(t or '')),ll(T['fast'][i])])
        json.dump(R,open(o+'.tmp','w'),ensure_ascii=False);os.replace(o+'.tmp',o);print(f,len(R),flush=True)
