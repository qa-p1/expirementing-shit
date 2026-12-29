"""score the labels that came back: hidden known lines and agreement with the machine readings"""
import json,gzip,glob,re,collections,unicodedata
P='/home/user/mini-pini-labels/';S=json.load(gzip.open(P+'pack/index.json.gz'))['sheets'];H=json.load(gzip.open(P+'pack/hints.json.gz'));K=json.load(open('/home/user/ocr/data/office/key.json'));nz=lambda s:re.sub(r'[\W_]','',unicodedata.normalize('NFC',s).lower())
def load():
    X=[]
    for f in sorted(glob.glob(P+'answers/s*.txt')):
        s=int(f[-8:-4]);seen=set()
        for l in open(f,encoding='utf8'):
            m=re.match(r'\s*(\d+)\s*\|\s*(ok|\?|x)\s*\|(.*)$',l.rstrip('\n'))
            if m and int(m[1]) not in seen and int(m[1])<=len(S[s-1][1]):n=int(m[1]);seen.add(n);X.append(dict(s=s,n=n,kind=S[s-1][0],mark=m[2],text=unicodedata.normalize('NFC',m[3].strip()),hints=H[s-1][n-1],known=K.get(f'{s}.{n}')))
    return X
if __name__=='__main__':
    import rapidfuzz.distance.Levenshtein as L
    X=load();print(len(X),'lines')
    for k in ('office','photo','hindi','line_hi','line_en'):
        A=[x for x in X if x['kind']==k];n=len(A);ag=lambda x:bool(nz(x['text'])) and nz(x['text']) in {nz(h) for h in x['hints']}
        print(k,n,' '.join(f"{g} {sum(x['mark']==g for x in A)} (agree {sum(x['mark']==g and ag(x) for x in A)})" for g in('ok','?','x')))
        for g in('ok','?'):
            Q=[x for x in A if x['known'] and x['mark']==g and x['text']]
            if Q:print('    known',g,len(Q),'all letters right',sum(nz(x['known'])==nz(x['text']) for x in Q),f"wrong letters {100*sum(L.distance(nz(x['known']),nz(x['text'])) for x in Q)/sum(len(nz(x['known'])) for x in Q):.1f}%",' | '.join(x['known']+' -> '+x['text'] for x in Q if nz(x['known'])!=nz(x['text']) and k in('line_hi','hindi'))[:500])
