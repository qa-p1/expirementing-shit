"""second pass over SSL-HWD: every word with a digit (dates, amounts, codes) that the first pass did not take. usage: sslnum.py IDX PART PARTS PERWRITER"""
import sys,re;sys.argv=[sys.argv[0],sys.argv[1],sys.argv[2],sys.argv[3],sys.argv[4]];import runpy
exec(open('src/sslhwd.py').read().split("if __name__=='__main__':")[0])
def numjob(d):
    r=random.Random('n'+d);w=web();o,c=cs[d];T=dict(x[:2] for x in csv.reader(io.StringIO(raw(w.get(o,o+c+600),o,o,c).decode('utf8','replace'))) if len(x)>=2);C=collections.Counter();K=[]
    I=sorted(by[d])
    for i,x in enumerate(I):
        t=T.get(x[2],'').strip()
        if len(t)<2 or len(t)>30 or not re.search(r'\d',t) or any(q not in CS for q in t):continue
        m=re.sub(r'\d','0',t);good=bool(re.search(r'\d.*[/\-.:,$%₹].*\d|[₹$%]|\d{3,}',t));K.append((C[m]+(0 if good else 6)+r.random(),i,t));C[m]+=1
    K=sorted(sorted(K)[:PER],key=lambda z:z[1]);out=[]
    j=0
    while j<len(K):
        e=j
        while e+1<len(K) and I[K[e+1][1]][0]-I[K[j][1]][0]<1500000 and I[K[e+1][1]][0]-I[K[e][1]][0]<150000:e+=1
        lo=I[K[j][1]][0];hi=I[K[e][1]][0]+I[K[e][1]][1]+400;buf=w.get(lo,hi)
        for _,i,t in K[j:e+1]:
            try:im=cv2.imdecode(np.frombuffer(raw(buf,I[i][0],lo,I[i][1]),np.uint8),0);assert im is not None and min(im.shape[:2])>=8
            except Exception:continue
            out.append((fit(im),t))
        j=e+1
    return d,out
me=W[part::parts];X=Writer(f'data/tmpssl/num_{part:02d}');E=Writer(f'data/hold/num_{part:02d}');n=0
with ThreadPoolExecutor(6) as p:
    for k,(d,o) in enumerate(p.map(numjob,me)):
        for im,t in o:(E if d in EX else X).add(im,t,'num_ssl')
        n+=len(o)
        if k%60==59:print(part,k+1,'writers',n,flush=True)
print('DONE',part,X.close(),E.close(),X.t[::max(1,len(X.t)//40)],flush=True)
