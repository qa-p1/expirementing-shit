"""add sheets to the running pack without touching the old ones. usage: duetmore.py REPO SHEETS   (batches are 4 sheets; the last old batch keeps its size)"""
import sys,json,glob,re,os,random,gzip,collections,unicodedata;sys.path.insert(0,'src');sys.argv=[sys.argv[0],'0','0','0',*sys.argv[1:]]
import duetpack as D;from duetpack import *;from shard import Reader as Sh
def lines(f):
    s=os.path.basename(f)[3:5];o=[]
    for x in pq.read_table(f).to_pylist():
        a,b=(unicodedata.normalize('NFC',x[k].strip()) for k in('fast','mini'))
        if nz(a)==nz(b) and x['conf']>.95 or len(nz(b))<2 or len(nz(a))<2:continue
        im=grey(x['png']);h,w=im.shape
        if h<20 or w<h*1.6 or w>30*h or im.std()<8:continue
        o.append(('line_'+s,x['page'],x['png'],[a,b],0,thumb(im)))
    return o
if __name__=='__main__':
    P,want=sys.argv[4]+'/pack/',int(sys.argv[5]);X={'line_hi':[],'line_en':[]}
    with Pool(4) as p:
        for l in p.imap(lines,sorted(glob.glob('data/lines/pg_*.parquet'))):
            for x in l:X[x[0]].append(x)
        X['office']=[x for l in p.imap(office,sorted(glob.glob('data/office/of_*.parquet'))) for x in l]
    I=json.load(gzip.open(P+'index.json.gz'));H=json.load(gzip.open(P+'hints.json.gz'));M=json.load(gzip.open('data/office/pages.json.gz'));key=json.load(open('data/office/key.json'));N0=len(I['sheets']);assert 'more' not in I
    used={(m,h[0]) for (k,_),mm,hh in zip(I['sheets'],M,H) if k=='office' for m,h in zip(mm,hh) if h};pages=collections.Counter(m for (k,_),mm in zip(I['sheets'],M) if k=='office' for m in mm);X['office']=[x for x in X['office'] if (x[1],x[3][0]) not in used]
    E=np.stack([thumb(grey(b)) for f in glob.glob('data/test/*.parquet') for b in pq.read_table(f,columns=['png'])['png'].to_pylist()]);r.seed(11);cap=dict(line_hi=40,line_en=30,office=9);Q=[]
    for k in X:
        Z=X[k];r.shuffle(Z);T=np.stack([x[5] for x in Z]);bad=np.concatenate([(T[i:i+2000]@E.T).max(1)>.97 for i in range(0,len(T),2000)]);n=collections.Counter(pages if k=='office' else {});o=[]
        for x,b in zip(Z,bad):
            if b or n[x[1]]>=cap[k]:continue
            n[x[1]]+=1;o.append(x)
        print(k,len(Z),'in an exam',int(bad.sum()),'usable',len(o),'pages',len({x[1] for x in o}));X[k]=o
    q=Sh('data/shards/v2_pagehi_1');J=[i for i,t in enumerate(q.t) if len(t)>12];r.shuffle(J);kn=[('known',q.t[i],cv2.imencode('.png',q.img(i))[1].tobytes(),[],0) for i in J[:150]]
    for k,m in(('line_hi',24),('line_en',24),('office',30)):
        L=X[k];g=[]
        while L:
            s=L[:m-1] if k=='line_hi' else L[:m];L=L[len(s):]
            if k=='line_hi' and kn and len(s)>8 and r.random()<.35:s=s+[kn.pop()]
            r.shuffle(s);g.append((k,s))
        if k=='office':g=g[:max(0,want-len(Q))]
        Q+=g
    r.shuffle(Q);Q=Q[:want//4*4];no=len(glob.glob(P+'pictures_*.bin'));w=open(f'{P}pictures_{no:02d}.bin','wb')
    for k,s in Q:
        it=[];hi=[];me=[]
        if w.tell()>4e7:w.close();no+=1;w=open(f'{P}pictures_{no:02d}.bin','wb')
        for x in s:
            im=grey(x[2])
            if im.shape[0]>80:im=cv2.resize(im,(round(im.shape[1]*80/im.shape[0]),80),interpolation=cv2.INTER_AREA)
            b=cv2.imencode('.jpg',im,[1,85])[1].tobytes() if k!='office' else min((cv2.imencode('.jpg',im,[1,85])[1].tobytes(),cv2.imencode('.png',im)[1].tobytes()),key=len)
            it.append([os.path.basename(w.name),w.tell(),len(b),im.shape[1],im.shape[0]]);w.write(b);hi.append(x[3]);me.append(x[1])
            if x[0]=='known':key[f"{len(I['sheets'])+1}.{len(it)}"]=x[1];hi[-1]=[];me[-1]=''
        I['sheets'].append([k,it]);H.append(hi);M.append(me)
    w.close();I['more']=N0;json.dump(I,gzip.open(P+'index.json.gz','wt'));json.dump(H,gzip.open(P+'hints.json.gz','wt'),ensure_ascii=False);json.dump(M,gzip.open('data/office/pages.json.gz','wt'));json.dump(key,open('data/office/key.json','w'),ensure_ascii=False)
    print('sheets added',len(Q),collections.Counter(k for k,_ in Q),'lines',sum(len(s) for _,s in Q),'batches',(N0+3)//4+len(Q)//4)
