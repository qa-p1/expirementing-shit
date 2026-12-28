"""lines like those on handwritten shop bills, written with real people's own digits and letters. usage: bills.py t|x OUT N SEED     (t = training writers, x = exam writers)"""
import sys,os,pickle,random,glob;sys.path.insert(0,'src');import cv2,numpy as np;cv2.setNumThreads(1)
def load_bank(k):
    B={}
    for f in sorted(glob.glob('data/bank/[cnl]*.pkl')):
        for w,d in pickle.load(open(f,'rb')).items():
            if w[0]==k: e=B.setdefault(w,{});[e.setdefault(c,[]).extend(v) for c,v in d.items()]
    if os.path.exists('data/bank/bad.json'):
        import json;D=json.load(open('data/bank/bad.json'))              # found by letting each writer write known words and numbers and reading them
        for w,q in D['letters']: [B[w].pop(c,None) for c in list(B.get(w,{})) if c.isalpha() and c.isupper()==(q=='up')]
        for w,c in D['digits']: w in B and B[w].pop(c,None)
    H=pickle.load(open(f'data/bank/hindi_digits_{k}.pkl','rb'))              # Hindi digits come from a public set without writer names
    for d in B.values(): d.update(H)
    return {w:d for w,d in B.items() if sum(c in d for c in '0123456789')==10}
ITEMS='shirt pant jeans jogger lower tshirt kurta kurti saree suit top frock legging jacket hoodie cap socks belt cotton lycra denim silk rayon wool net print plain check black white blue red green grey navy pink yellow full half baby kids mens ladies girls boys fancy polo collar round neck cargo short trouser track dress cloth roll bag box packet dozen rice sugar atta dal tea oil soap salt milk ghee flour poha besan masala turmeric chilli wire bulb switch pipe tape nut bolt screw paint brush cement sand brick steel rod sheet glass door lock hinge handle paper pen file copy register labour freight packing cartage discount advance balance total cash credit paid due old new big small medium large single double wide'.split()
UNITS=['Pc','Pcs','pc','pcs','PCS','Kg','kg','KG','Mtr','mtr','Ltr','Doz','doz','Box','Set','Nos','Bag','gm','Pkt','No']
def comma(n):
    s=str(n)
    if len(s)<=3: return s
    a,b=s[:-3],s[-3:];g=[]
    while a: g.insert(0,a[-2:]);a=a[:-2]
    return ','.join(g)+','+b
def amount(r):
    k=r.random();n=r.randint(1,9)*10**r.randint(1,5)+r.randrange(10**r.randint(1,5)) if k<.35 else r.randint(1,400)*r.choice([5,10,20,50,100,250,500,1000]) if k<.8 else r.randint(1,99999);return max(1,n)
def money(r):
    n=amount(r);s=comma(n) if r.random()<.45 else str(n);k=r.random();return s+('/-' if k<.17 else '.00' if k<.25 else '/=' if k<.27 else f'.{r.randint(1,99):02d}' if k<.33 else '=00' if k<.35 else '')
def size(r):
    k=r.random();a=r.randrange(18,46,2);return f'{a}/{a+r.choice([2,4,6,8,10])}' if k<.5 else f'{a}-{a+r.choice([4,6,8])}' if k<.6 else f'{a}x{r.randrange(20,60,2)}' if k<.7 else r.choice(['S','M','L','XL','XXL','3XL','M-XL','S/M','L/XL']) if k<.9 else str(a)
def date(r): d,m,y=r.randint(1,31),r.randint(1,12),r.randint(15,29);s=r.choice('///-.');return f'{d:02d}{s}{m:02d}{s}{y}' if r.random()<.5 else f'{d}{s}{m}{s}{2000+y if r.random()<.5 else y}'
def rate(r): return str(r.choice([r.randrange(5,2000,5),r.randrange(10,990,10),r.randint(1,999)]))+(r.choice(['.50','.25','.75']) if r.random()<.08 else '/-' if r.random()<.08 else '')
WORDS={}
def item(r):
    if WORDS and r.random()<.62: return ' '.join('\x01'+r.choice(WORDS['hi' if h else 'en'])[0]+'\x02' for h in [r.random()<.45] for _ in range(r.choice([1,1,2,2,3])))
    w=' '.join(r.choice(ITEMS) for _ in range(r.choice([1,1,2,2,3])));k=r.random();return w.upper() if k<.3 else w.title() if k<.7 else w
def row(r): n=r.randint(1,30);return r.choice([f'{n}',f'{n})',f'({n})',f'{n}.',f'{n}-'])
def text(r):
    q=lambda:str(r.choice([r.randint(1,20),r.randrange(4,600,4),r.randint(1,999)]));k=r.random()
    if k<.24: return money(r)
    if k<.31: return size(r)
    if k<.38: return rate(r)
    if k<.43: return q()
    if k<.47: return date(r)
    if k<.55: return f'{q()} {r.choice(UNITS)}'
    if k<.62: return f'{row(r)} {q()} {r.choice(UNITS)}'
    if k<.74: return ' '.join(x for x in(row(r) if r.random()<.6 else '',item(r),size(r) if r.random()<.35 else '',q() if r.random()<.5 else '',rate(r),money(r) if r.random()<.6 else '') if x)
    if k<.80: return f'{size(r)} {item(r)} {rate(r)}'
    if k<.86: return f"{q()} {r.choice(['x','x','x','*'])} {rate(r)}"+(f' = {money(r)}' if r.random()<.6 else '')
    if k<.92: return r.choice(['Total','TOTAL','G.Total','Grand Total','Sub Total','Balance','Advance','Cash','Paid','Due','Disc','Less','Old Bal','GST','CGST','SGST','Freight','Rs.','Rs','₹'])+r.choice([' ',' - ',' = ',': '])+(f'{r.choice([5,12,18,28,2.5,9,6])}% ' if r.random()<.12 else '')+money(r)
    if k<.95: return r.choice(['No.','Bill No.','No','Mob.','Ph.'])+' '+(str(r.randint(6*10**9,10**10-1)) if r.random()<.45 else str(r.randint(1,9999)))
    if k<.97: return str(r.randint(6*10**9,10**10-1))
    return item(r)
DATES=bool(os.environ.get('DATES'));TIGHT=bool(os.environ.get('TIGHT'));SHOP=bool(os.environ.get('SHOP'));CAPS=bool(os.environ.get('CAPS'));CELLS=bool(os.environ.get('CELLS')) or DATES or TIGHT or SHOP
def dates(r):
    """dates and short numbers the way people really write them: wide gaps, tiny raised zeros, a straight stroke for a slash. The gaps are never part of the answer"""
    k=r.random();d,m=r.randint(1,31),r.randint(1,12);y=r.choice([r.randint(2000,2035),r.randint(2000,2035),r.randint(1900,1999)]);s=r.choice('////--.');z=r.random()<.6;D=f'{d:02d}' if z else str(d);M=f'{m:02d}' if z else str(m);Y=str(y) if r.random()<.65 else f'{y%100:02d}'
    if k<.74:return D+s+M+s+Y
    if k<.79:return r.choice(['Date ','Date: ','Dt. ','DATE '])+D+s+M+s+Y
    if k<.83:return M+s+Y
    if k<.86:return f"{D} {r.choice(['Jan','Feb','March','April','May','June','July','Aug','Sept','Oct','Nov','Dec'])} {Y}"
    return str(r.choice([r.randint(1,99),r.randint(100,999),r.randint(100,999),r.randint(1000,9999)]))
def tight(r):
    """squeezed shop writing: digits touch the slash, ink runs into the table lines, two or three cells in one picture"""
    d,m,y=r.randint(1,31),r.randint(1,12),r.choice([r.randint(23,28),r.randint(0,35)]);z=r.random();D=f'{d:02d}' if z<.7 else str(d);M=f'{m:02d}' if z<.7 else str(m);s='/' if r.random()<.88 else r.choice('-.');da=D+s+M+s+(f'{y:02d}' if r.random()<.8 else f'20{y:02d}');G=lambda *q:'\x03'.join(q)
    k=r.random();a=str(amount(r));e=r.choice(['','','/-','/-','/-','/=','-']);dec=f"{r.randint(20,9999)}.{r.choice([r.randint(0,99),r.randrange(0,100,5)]):02d}";u=r.choice('HLKCM');no=str(r.choice([r.randint(100,999),r.randint(1000,9999)]))
    if k<.38:return (r.choice(['Date ','Dt. ','Date: ']) if r.random()<.12 else '')+da
    if k<.50:return G(u,no,da) if r.random()<.6 else G(no,da)
    if k<.58:return G(a+e,u,no,da)
    if k<.66:return G(dec,u) if r.random()<.6 else dec
    if k<.80:return a+e
    if k<.88:return no if r.random()<.6 else a
    if k<.94:return f"{r.randint(1,99)}{r.choice(['Pcs','P','Pc','Mtr'])}"
    return f"{r.randint(2,60)}{r.choice('xX')}{r.randrange(5,900,5)}"
def shop(r):
    """a line of a clothing shop's bill: count, size, item, rate, amount"""
    w=lambda l:'\x01'+r.choice(l)+'\x02';U=[x for x in SW if x.rstrip('.').lower() in('pcs','pc','ps','mtr','doz','pair','set')];I=[x for x in SW if x not in U];q=str(r.choice([r.randint(1,60),r.randrange(4,500,4),r.randrange(10,500,10)]));qt=q+(w(U) if r.random()<.6 else r.choice(['P',' P','P','Pcs','']));a=r.randrange(18,46,2);sz=f"{a}{r.choice(['/','/','/','x','-'])}{a+r.choice([2,4,6,8,10,12])}";it=' '.join(w(I) for _ in range(r.choice([1,2,2,3])));rt=str(r.choice([r.randrange(50,900,5),r.randrange(100,900,10)]))+r.choice(['','','','/-','/=']);am=(comma if r.random()<.25 else str)(amount(r))+r.choice(['','','','/-','/='])
    k=r.random();n=f"{r.randint(1,15)}{r.choice([')',')','.',' '])} " if r.random()<.35 else ''
    if k<.22:return qt
    if k<.42:return n+it
    if k<.62:return f'{n}{qt} {sz} {it} {rt}'
    if k<.78:return f'{qt} {it} {rt} {am}'
    if k<.90:return f'{it} {rt}' if r.random()<.5 else f'{sz} {it}'
    return f'({it})' if r.random()<.5 else f'{it} ({r.choice("PCSFD")}) {rt}'
SW=[];VO=[]
NAMES='INDORE DELHI MUMBAI SURAT JAIPUR KANPUR PUNE NAGPUR BHOPAL LUCKNOW AGRA PATNA RAIPUR UJJAIN KOTA MEERUT RAM SHYAM RAJU SURESH MAHESH RAKESH ANIL SUNIL VIJAY SANJAY PRIYA POOJA NEHA KUMAR SHARMA VERMA GUPTA SINGH PATEL JAIN KHAN YADAV JOSHI MISHRA TRADERS TEXTILES GARMENTS STORES AGENCY ENTERPRISES BROTHERS FASHION COLLECTION CREATION APPAREL HOSIERY TRANSPORT ROAD MARKET NAGAR COLONY STREET NEAR OPP SHOP FLAT PLOT FLOOR BLOCK SECTOR'.split()
def caps(r):
    """capitals, and separate printed letters: names, headings, forms, labels"""
    w=lambda:(r.choice(NAMES) if r.random()<.3 else r.choice(VO)).upper();n=lambda:str(r.choice([r.randint(1,99),r.randint(100,9999)]));k=r.random()
    if k<.40:return w()
    if k<.66:return ' '.join(w() for _ in range(r.choice([2,2,3,4])))
    if k<.74:return f"{w()} {r.choice(['NO.','NO','-','.',':',''])} {n()}".replace('  ',' ')
    if k<.79:return '.'.join(r.choice('ABCDEGHIJKLMNPRSTUVW') for _ in range(r.choice([2,3])))+'. '+w()
    if k<.83:return f"{r.choice('ABCDEFGH')}-{n()} {w()} {w()}"
    if k<.86:return ''.join(r.choice('ABCDEFGHJKLMNPRSTUVWXYZ') for _ in range(r.randint(2,4)))+n()
    z=[r.choice(VO) for _ in range(r.choice([1,1,2,3,4]))];return ' '.join(z) if r.random()<.5 else ' '.join(x.title() for x in z)
def cells(r):
    """what new suppliers' bills get wrong: dates and sizes with every kind of slash, and several table cells read in one go"""
    sz=lambda:(lambda a:f"{a}{r.choice(['/','/','/','X','x','-'])}{a+r.choice([2,4,6,8,10,12])}")(r.randrange(18,46,2));am=lambda:(comma if r.random()<.25 else str)(amount(r))
    end=lambda:r.choice(['','','','/-','/-','/=','-00','-00','.00','/']);qt=lambda:str(r.choice([r.randint(1,60),r.randrange(4,500,4),r.randrange(10,500,10)]))+r.choice(['','','','P','P','Pcs','Pc',' P']);ds=lambda:str(r.choice([r.randint(100,9999),r.randint(1000,99999)]));rt=lambda:str(r.choice([r.randrange(50,1500,5),r.randrange(100,900,10)]))+r.choice(['','','','/-','/=','.']);G=lambda q:'\x03'.join(q);k=r.random()
    if k<.26: return (r.choice(['Date ','Date: ','Dt. ','']) if r.random()<.3 else '')+date(r)
    if k<.40: return sz()
    if k<.50: return f"{row(r) if r.random()<.4 else ds()} {qt() if r.random()<.5 else ''} {sz()} {rt() if r.random()<.5 else ''}"
    if k<.62: return G([am()+end(),r.choice('HLKC')] if r.random()<.4 else [am()+end()])+'\x03'+G([str(r.randint(1,9999)),date(r)])
    if k<.72: return G([qt(),ds(),rt(),am()+end()][r.randrange(3):])
    if k<.84: return G([qt(),(sz()+' ' if r.random()<.6 else '')+item(r)]+([ds()] if r.random()<.6 else [])+[rt(),am()+end()])
    if k<.93: return am()+end()
    return G([ds(),qt(),rt(),am()+end()])
HD=.06;DEV=str.maketrans('0123456789','०१२३४५६७८९')
def pen(h,w): return np.zeros((h,w),np.float32)
class Hand:
    """one person's writing for one line"""
    def __init__(s,r,B,w):
        s.r=r;s.d=B[w];m=[x[1] for c in '0123456789' for x in s.d[c][:2]];s.t=float(np.clip(np.median([(a>110).sum()/max(1,cv2.countNonZero(cv2.morphologyEx((a>110).astype(np.uint8),cv2.MORPH_GRADIENT,np.ones((3,3),np.uint8))))*2.6 for a in m]),2,6));s.wave=r.random()<.35;s.far=r.random()<.25;s.gap=r.uniform(-3,7);s.sc=r.uniform(.8,1.12);s.sq=r.uniform(.78,1.08);s.air=(r.choice([0,r.uniform(0,20),r.uniform(10,70)]) if DATES else 0);s.tiny=DATES and r.random()<.4;s.lift=r.uniform(-.1,.55);s.bar=TIGHT and r.random()<.5;s.tz=r.uniform(.4,.75)
        if CAPS:s.gap=r.uniform(-5,9);s.sq=r.uniform(.7,1.1)
        if TIGHT:s.gap=r.uniform(-9,3);s.far=False;s.sq=r.uniform(.62,1.02);s.tiny=r.random()<.25;s.over=r.uniform(0,9)
    def barred(s,a):
        """a 7 with a stroke through its stem, the way much of India and Europe writes it"""
        r=s.r;h,w=a.shape;p=round(h*.16);a=cv2.copyMakeBorder(a,0,0,p,p,cv2.BORDER_CONSTANT);y=round(h*r.uniform(.42,.62));x=np.where(a[y]>90)[0]
        if not len(x):return a
        m=float(x.mean());l=h*r.uniform(.18,.42);q=h*r.uniform(.16,.45);k=h*r.uniform(-.16,.08);cv2.line(a,(int(max(1,m-l)),int(y-k)),(int(min(a.shape[1]-2,m+q)),int(y+k)),255,max(1,round(s.t*r.uniform(.6,1.1))),cv2.LINE_AA);z=np.where((a>60).any(0))[0];return a[:,z[0]:z[-1]+1]
    def glyph(s,c):
        """ink map and the height of its foot above the line"""
        r=s.r
        if c in s.d:
            o,a=r.choice(s.d[c]);a=s.barred(a) if c=='7' and s.bar else a;f=s.sc*r.uniform(.93,1.07)*(s.tz if s.tiny and c=='0' else 1.);o-=(s.lift*(1-f/s.sc)*40/max(f,.1) if s.tiny and c=='0' else 0);return cv2.resize(a,(max(3,round(a.shape[1]*f*s.sq)),max(6,round(a.shape[0]*f))),interpolation=cv2.INTER_AREA).astype(np.float32)/255,round(o*f)
        t=max(1,round(s.t));H=40*s.sc;j=lambda v:r.uniform(-v,v);L=lambda im,P:cv2.polylines(im,[np.int32([[round(x*8),round(y*8)] for x,y in P])],False,1.,t,cv2.LINE_AA,3)
        if c in '.,': im=pen(int(t*3+6),int(t*2+6));y=3+t;L(im,[(3+t/2,y),(3+t/2+(j(1) if c=='.' else -t*.8),y+(j(1) if c=='.' else t*1.8+2))]);return im,round((1 if c=='.' else 8)*s.sc)
        if c=='/' and CELLS:
            h2=H*r.choice([r.uniform(.95,1.3),r.uniform(1.2,1.9)]);sl=r.choice([r.uniform(0,.14),r.uniform(.08,.45),r.uniform(.3,.7)])*h2;W=int(sl)+t+8;b=r.uniform(-.08,.08)*h2;im=pen(int(h2)+8,W+int(abs(b))+2);x0=4+t/2+abs(b)/2;L(im,[(x0+sl*(1-u)+b*4*u*(1-u)*.5,4+u*h2) for u in np.linspace(0,1,7)]);return im,round(H*r.uniform(.05,.45))
        if c in '/|': im=pen(int(H*1.3),int(H*.6)+8);W=im.shape[1];x=(W-4 if c=='/' else W/2+j(2));L(im,[(x,3),(x/2+3+j(2) if c=='/' else W/2+j(1.5),H*.65),(4 if c=='/' else W/2+j(2),H*1.3-4)]);return im,round(H*.15)
        if c=='-': W=int(H*r.uniform(.3,.7))+6;im=pen(t+10,W);L(im,[(3,(t+10)/2+j(2)),(W-3,(t+10)/2+j(2))]);return im,round(-H*.38)
        if c=='=': W=int(H*r.uniform(.4,.8))+6;im=pen(int(H*.35)+10,W);[L(im,[(3,y+j(1.5)),(W-3,y+j(1.5))]) for y in(5,im.shape[0]-5)];return im,round(-H*.25)
        if c in 'x×X*+': k=H*r.uniform(.42,.7);im=pen(int(k)+6,int(k)+6);a=3;b=k+3;m=(a+b)/2;L(im,[(a,a+j(2)),(b,b+j(2))] if c!='+' else [(a,m),(b,m+j(2))]);L(im,[(b,a+j(2)),(a,b+j(2))] if c!='+' else [(m,a),(m+j(2),b)]);c=='*' and L(im,[(a,m),(b,m)]);return im,round(-H*r.uniform(.05,.25))
        if c in '()': W=int(H*.32)+6;im=pen(int(H*1.25),W);P=[(W-4,3),(4+j(1),H*.6),(W-4,H*1.25-4)];P=P if c=='(' else [(W-x,y) for x,y in P];L(im,[tuple((1-u)**2*np.array(P[0])+2*u*(1-u)*np.array(P[1])+u*u*np.array(P[2])) for u in np.linspace(0,1,9)]);return im,round(H*.12)
        if c==':': im=pen(int(H*.55),t+8);x=(t+8)/2;[cv2.circle(im,(int(x),int(y)),max(1,t//2+1),1.,-1,cv2.LINE_AA) for y in(t+2,H*.55-t-2)];return im,round(-H*.1)
        if c=='%': W=int(H*.8)+6;im=pen(int(H)+4,W);L(im,[(W-5,4),(5,H-2)]);cv2.circle(im,(int(W*.25),int(H*.27)),int(H*.13),1.,t,cv2.LINE_AA);cv2.circle(im,(int(W*.75),int(H*.75)),int(H*.13),1.,t,cv2.LINE_AA);return im,0
        if c=='₹': W=int(H*.62)+6;im=pen(int(H)+4,W);L(im,[(3,4),(W-3,4+j(1))]);L(im,[(3,H*.27),(W-3,H*.27+j(1))]);L(im,[(W*.3,4),(W*.72,H*.12),(W*.7,H*.38),(4,H*.5),(W*.7,H-2)]);return im,0
        return None
    def zeros(s,n):
        """00 written in one go, the way shopkeepers end an amount"""
        r=s.r;H=40*s.sc*r.uniform(.45,.85);t=max(1,round(s.t));w=H*r.uniform(.55,.95);W=int(n*w*1.05+H*.8)+12;im=pen(int(H)+12,W);P=[];st=r.uniform(-.4,.6)
        for i in range(n):
            for u in np.linspace(0,1,13): a=2*np.pi*(u*1.05)-np.pi/2-.3;P.append((6+w/2+i*w*1.05+np.cos(a)*w*.42+r.uniform(-.4,.4),6+H/2+np.sin(a)*H*.45))
        if r.random()<.6: P.append((W-5,6+H*r.uniform(.05,.3)))
        cv2.polylines(im,[np.int32([[round(x*8),round(y*8)] for x,y in P])],False,1.,t,cv2.LINE_AA,3);return im,round(r.choice([0,0,-H*.15]))
    def word(s,t):
        """a whole joined-up word by a real writer"""
        a=s.r.choice(IDX.get('~'+t) or IDX[t]) if SHOP else s.r.choice(IDX[t]);f=s.sc*s.r.uniform(.85,1.2)*(1.3 if t[0]>'\u0900' else 1.1);a=cv2.resize(a,(max(3,round(a.shape[1]*f*s.sq)),round(a.shape[0]*f)),interpolation=cv2.INTER_LINEAR).astype(np.float32)/255;a=np.clip(a*1.5,0,1);k=round(s.t*.55);a=cv2.dilate(a,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(k,k))) if k>1 else a;return a,round(a.shape[0]*s.r.uniform(.08,.2))
    def line(s,t):
        r=s.r;G=[];x=6;i=0;s.grid=[];drift=r.uniform(-.05,.05)
        while i<len(t):
            c=t[i]
            if c=='\x01': e=t.index('\x02',i);g=s.word(t[i+1:e]);i=e+1;G.append((x,)+g);x+=g[0].shape[1]+4;continue
            if c=='\x03': x+=r.uniform(2,34);s.grid.append(x);x+=r.uniform(2,34);i+=1;continue
            if c==' ': x+=r.uniform(40,120) if s.far and r.random()<.6 else r.uniform(14,34);i+=1;continue
            n=0
            while i+n<len(t) and t[i+n]=='0': n+=1
            if s.wave and n>=2 and i>0 and (i+n==len(t) or not t[i+n].isdigit()): m=2 if n>3 else n;g=s.zeros(n);i+=n
            else:
                g=s.glyph(c);i+=1
                if g is None: return None
            if s.air and c in '/-.' and i>1:x+=s.air*r.uniform(.6,1.4)
            if TIGHT and i>1 and (c=='/' or t[i-2]=='/'):x-=r.uniform(0,s.over)
            G.append((x,)+g);x+=max(3,g[0].shape[1]+s.gap*r.uniform(.4,1.3))
            if s.air and c in '/-.':x+=s.air*r.uniform(.6,1.4)
        up=max(a.shape[0]-o for _,a,o in G)+6;dn=max(o for _,_,o in G)+6;W=int(x)+14;C=pen(int(up+max(dn,4))+10,W)
        for x,a,o in G:
            y=int(up-a.shape[0]+o+drift*x*.5+r.uniform(-1.5,1.5));y=min(max(0,y),C.shape[0]-a.shape[0]);x=int(max(0,x));w=min(a.shape[1],W-x);C[y:y+a.shape[0],x:x+w]=np.maximum(C[y:y+a.shape[0],x:x+w],a[:,:w])
        return C
def paper(r,C,grid=()):
    """put the ink on paper: ruled lines, table lines, shade, pen colour, a neighbour's leftovers"""
    n=np.random.RandomState(r.randrange(2**31));h,w=C.shape;a,b=r.randint(2,14),r.randint(2,14);lf=r.randint(0,14);rt=r.randint(0,14)
    if TIGHT:a,b,lf,rt=(r.randint(0,7) for _ in range(4));q=r.randint(0,8);C=C[:,q:C.shape[1]-r.randint(0,14)]if r.random()<.6 else C;grid=[g-q for g in grid]
    C=cv2.copyMakeBorder(C,a,b,lf,rt,cv2.BORDER_CONSTANT);h,w=C.shape
    if r.random()<.45: k=r.randint(1,2);C=cv2.dilate(C,np.ones((k+1,k+1),np.uint8)) if r.random()<.35 else cv2.erode(C,np.ones((2,2),np.uint8))
    P=np.full((h,w),r.uniform(150,248),np.float32)+cv2.resize(n.normal(0,r.uniform(1,9),(3,6)).astype(np.float32),(w,h),interpolation=cv2.INTER_CUBIC)+n.normal(0,r.uniform(.5,4),(h,w));L=np.zeros((h,w),np.float32)
    if r.random()<.5: y=h-r.randint(1,max(2,b+6));cv2.line(L,(0,y),(w,y+r.randint(-3,3)),1.,r.choice([1,1,2]),cv2.LINE_AA)
    if r.random()<.15: y=r.randint(0,a);cv2.line(L,(0,y),(w,y),1.,1,cv2.LINE_AA)
    for x in([r.randint(0,6)] if r.random()<(.6 if TIGHT else .25) else [])+([w-r.randint(1,9)] if r.random()<(.6 if TIGHT else .25) else []): cv2.line(L,(x,0),(x+r.randint(-2,2),h),1.,r.choice([1,2]),cv2.LINE_AA)
    if grid:
        tw,le,e=r.choice([1,1,2,2,3]),r.uniform(-3,3),r.random()<.4
        for x in list(grid)+([w-lf-r.randint(0,4)] if e else []): x=int(x+lf);cv2.line(L,(x,0),(round(x+le),h),1.,tw,cv2.LINE_AA)
    P*=1-L*r.uniform(.12,.85 if grid else .6);d=r.uniform(.42,.92);C=cv2.GaussianBlur(C,(0,0),r.uniform(.3,1.1))*(1-n.uniform(0,.35)*np.clip(cv2.resize(n.uniform(0,1,(6,max(2,w//9))).astype(np.float32),(w,h)),0,1));o=np.clip(P*(1-C*d),0,255).astype(np.uint8)
    if TIGHT and r.random()<.6:z=r.randint(20,40);o=cv2.resize(cv2.resize(o,(max(8,round(w*z/h)),z),interpolation=cv2.INTER_AREA),(w,h),interpolation=cv2.INTER_CUBIC)
    return o
IDX={}
def tidy(a):
    """no dirt or rough paper around the word"""
    n,_,s,_=cv2.connectedComponentsWithStats((a>70).astype(np.uint8));z=s[1:,4];return n>1 and (z<12).sum()<=4 and z.max()>.12*z.sum() and s[1:,3].max()>14
def words(k):
    for l in('en','hi'):
        P=pickle.load(open(f'data/bank/words_{l}_{k}.pkl','rb'));[IDX.setdefault(t,[]).append(a) for t,a in P if tidy(a)];WORDS[l]=[(t,) for t in sorted({t for t,_ in P if t in IDX})]
def make(r,B,W,t=None):
    for _ in range(20):
        s=t or (caps(r) if CAPS else shop(r) if SHOP else tight(r) if TIGHT else dates(r) if DATES else cells(r) if CELLS else text(r))
        if t is None and r.random()<HD: s=s.translate(DEV)
        u=''.join(x.split('\x02')[-1] for x in s.split('\x01'));al=any(c.isalpha() and c!='x' for c in u);w=r.choice(W[1] if al else W[2] if TIGHT and r.random()<.35 else W[0]);D=B[w];s=s if all(not c.isalpha() or c in D or c in 'xX' for c in u) else None
        if not s: continue
        H=Hand(r,B,w);C=H.line(s)
        if C is not None and C.shape[1]<1700: return paper(r,C,H.grid),' '.join(s.replace('\x01','').replace('\x02','').replace('\x03',' ').split())
if __name__=="__main__":
    if len(sys.argv)>5: HD=float(sys.argv[5])
    from shard import Writer;k,o,n,sd=sys.argv[1],sys.argv[2],int(sys.argv[3]),int(sys.argv[4]);r=random.Random(sd);B=load_bank(k);W=[sorted(B),sorted(w for w in B if sum(c.isalpha() for c in B[w])>=20)];W.append([w for w in W[0] if w[1]=='c'] or W[0]);print('cvl',len(W[2]));S=Writer(o);words(k)
    if CAPS:import re;VO[:]=[w for w in {re.sub(r'[^a-z]','',x.lower()) for l in open('data/en.txt',encoding='utf8') for x in l.split()} if 2<=len(w)<=13];VO.sort();print('words',len(VO))
    if SHOP:
        for a,b in pickle.load(open('data/bank/words_shop_t.pkl','rb')):IDX.setdefault('~'+a,[]).append(b);SW.append(a)
        SW[:]=sorted(set(SW))
    for _ in range(n):
        q=make(r,B,W)
        if q: S.add(q[0],q[1],'bill')
    print(o,S.close(),'lines',len(W[0]),'writers',len(W[1]),'with letters')
