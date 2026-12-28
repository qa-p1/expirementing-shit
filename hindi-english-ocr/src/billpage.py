"""whole handwritten bills on ruled paper, each by one exam writer, to test the scanner's columns and sums. usage: billpage.py make N | test ONNX PART PARTS | sum NAME"""
import sys,os,json,random,glob;sys.path.insert(0,'src');import cv2,numpy as np
D=os.environ.get('BD','data/billpages/')
if sys.argv[1]=='make':
    import bills;from bills import *;os.makedirs(D,exist_ok=True);r=random.Random(int(os.environ.get('SEED','21')));B=load_bank('x');words('x');W=[sorted(B),sorted(w for w in B if sum(c.isalpha() for c in B[w])>=20)];G=[]
    for n in range(int(sys.argv[2])):
        w=r.choice(W[1]);up=sum(c.isupper() for c in B[w])>=26;low=sum(c.islower() for c in B[w])>=26;case=str.upper if up and (not low or r.random()<.5) else str.lower;h=Hand(r,B,w);h.far=False;sc=r.uniform(.72,.98);H,Wd=1700,1240;C=np.zeros((H,Wd),np.float32);step=r.randint(72,104);y=r.randint(260,420);k=r.randint(2,9);no=r.random()<.7;unit=case(r.choice(['','','Pc','Pcs','Kg','Mtr']));sz=r.random()<.55;comma_=r.random()<.35;tail=r.choice(['','','/-','.00']);qlast=r.random()<.35;tot=0;q_=0;R=[]
        def put(t,x,y,right=False):
            c=h.line(t)
            if c is None: return x
            c=cv2.resize(c,None,fx=sc,fy=sc);a,b=c.shape;x=int(x-b if right else x);yy=int(y-a*.75+r.uniform(-5,5));x=max(4,min(x,Wd-b-4));yy=max(0,min(yy,H-a));C[yy:yy+a,x:x+b]=np.maximum(C[yy:yy+a,x:x+b],c);return x+b
        X=dict(no=60,qty=150,size=330,item=480 if sz else 340,rate=930,amt=1190)
        if qlast: X.update(item=150 if not sz else 300,size=150,qty=640)
        put(case(r.choice(['Bill No. ','No. ']))+str(r.randint(1,999)),60,y-170);put(date(r),1180,y-170,True)
        for i in range(k):
            q=r.choice([r.randint(1,30),r.randrange(4,300,4),r.randint(1,200)]);rt=r.choice([r.randrange(10,990,10),r.randrange(5,995,5),r.randint(12,999)]);a=q*rt;s=f'{(b0:=r.randrange(18,40,2))}/{b0+r.choice([4,6,8])}';it=case(' '.join(r.choice([w for w in ITEMS if len(w)<8]) for _ in range(r.choice([1,1,1,2]))));tot+=a;q_+=q;f=(comma(a) if comma_ else str(a))+tail
            if no: put(f'{i+1})',X['no'],y)
            put(f'{q} {unit}'.strip(),X['qty'],y);sz and put(s,X['size'],y);put(it,X['item'],y);put(str(rt),X['rate'],y,True);put(f,X['amt'],y,True);R.append([q,s if sz else '',it,rt,a]);y+=step
        cv2.line(C,(X['amt']-190,int(y-step*.55)),(X['amt'],int(y-step*.55)),1.,3,cv2.LINE_AA);y+=8;put((comma(tot) if comma_ else str(tot))+tail,X['amt'],y,True)
        if r.random()<.5: put(str(q_),X['qty'],y)
        N=np.random.RandomState(n);P=np.full((H,Wd),r.uniform(175,240),np.float32)+cv2.resize(N.normal(0,16,(4,3)).astype(np.float32),(Wd,H),interpolation=cv2.INTER_CUBIC)+N.normal(0,3,(H,Wd))
        if r.random()<.8:
            o=r.randint(0,60)
            for yy in range(o,H,r.choice([64,72,80])): P[yy:yy+2]*=r.uniform(.72,.9)
        I=np.clip(P*(1-cv2.GaussianBlur(C,(0,0),.9)*r.uniform(.6,.88)),0,255).astype(np.uint8);t=r.uniform(-7,7);M=cv2.getRotationMatrix2D((Wd/2,H/2),t,.9);bg=int(r.uniform(40,120));I=cv2.warpAffine(I,M,(Wd,H),borderValue=bg,flags=cv2.INTER_AREA);cv2.imwrite(f'{D}{n:02}.jpg',I,[1,85]);G.append(dict(rows=R,total=tot,tilt=t,writer=w))
    json.dump(G,open(D+'gt.json','w'));print(len(G),'bills')
elif sys.argv[1]=='test':
    from minipini import *;o,a,p=sys.argv[2],int(sys.argv[3]),int(sys.argv[4]);M=MiniPini(o,threads=1);G=json.load(open(D+'gt.json'));O=[]
    for n in range(a,len(G),p):
        r=M.scan(cv2.imread(f'{D}{n:02}.jpg'));h=handbill(group_rows(r['segs']));g=G[n];T=h['rows'][1:-1] if h else [];Hd=h['rows'][0] if h else [];col=lambda k:Hd.index(k) if k in Hd else None;num=lambda s:float(s) if s.replace('.','').isdigit() else None;have=[(num(t[col('Qty')]),num(t[col('Rate')]) if col('Rate') else None,num(t[col('Amount')])) for t in T];ok=0
        for q,s,i,rt,am in g['rows']:
            if (q,rt,am) in have: ok+=1;have.remove((q,rt,am))
        O.append(dict(n=n,found=bool(h),rows=len(g['rows']),ok=ok,extra=len(have),total=bool(h) and h['total']==g['total'],wrong_total=bool(h) and h['total'] not in(None,g['total']),read=[' | '.join(x.text for x in q) for q in group_rows(r['segs'])]))
    json.dump(O,open(f'out/{os.environ.get("TG","billpage")}_{os.path.basename(o)[:-5]}_{a}.json','w'),ensure_ascii=False)
else:
    O=[x for f in glob.glob(f'out/{os.environ.get("TG","billpage")}_{sys.argv[2]}_*.json') for x in json.load(open(f))];n=len(O);print(f"{sys.argv[2]}: {n} bills | table found {sum(x['found'] for x in O)} | rows fully right (qty, rate, amount) {sum(x['ok'] for x in O)} of {sum(x['rows'] for x in O)} | made-up or wrong rows {sum(x['extra'] for x in O)} | total proven {sum(x['total'] for x in O)}, WRONG total claimed {sum(x['wrong_total'] for x in O)}");print('worst:',[(x['n'],x['ok'],x['rows'],x['found']) for x in sorted(O,key=lambda x:x['ok']-x['rows'])[:12]])
