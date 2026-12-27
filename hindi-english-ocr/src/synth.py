"""Synthetic lines: print, handwriting fonts, invoice-style strings, and real handwritten words joined into lines."""
import sys; sys.path.insert(0,'src')
import random,glob,re,os,cv2,numpy as np,unicodedata
from PIL import Image,ImageDraw,ImageFont,features
from fontTools.ttLib import TTFont
from shard import Writer
G='data/fonts/gf/'
def fonts():
    import pickle
    c='data/fonts/list.pkl'
    if os.path.exists(c): return pickle.load(open(c,'rb'))
    deva=set(open('data/fonts/deva.txt').read().split()); hand=set(open('data/fonts/hand.txt').read().split()); L=dict(hi=[],hihand=[],en=[],enhand=[])
    bad=re.compile(r'barcode|redacted|flow|icons|emoji|blank|rubik(80|beast|bub|burn|dirt|dist|gem|glitch|iso|lines|maps|marker|maze|micro|moon|pix|puddles|scribble|spray|storm|vinyl|wet)|wavefont|linefont|adobe|kapakana|yuji|hachi|zen|klee|nanum|gaegu|gamja|hi.?melody|poorstory|liujian|longcang|zhimang|mashan|yomogi|darumadrop|cherrybomb|guides',re.I)
    for f in sorted(glob.glob(G+'ofl/*/*.ttf')):
        d='ofl/'+f.split('/')[-2]
        if bad.search(f): continue
        try: cm=TTFont(f,lazy=True).getBestCmap()
        except Exception: continue
        if d in deva and all(ord(x) in cm for x in 'कखगािीुूेैोौं्।'): L['hihand' if d in hand else 'hi'].append((f,frozenset(cm)))
        if all(ord(x) in cm for x in 'abcxyzABCXYZ0123456789.,'): L['enhand' if d in hand else 'en'].append((f,frozenset(cm)))
    pickle.dump(L,open(c,'wb')); return L
def money(r):
    v=r.choice([r.uniform(1,999),r.uniform(1e3,99999),r.uniform(1e5,5e7)]); a,b=f'{v:.2f}'.split('.'); 
    s=a if len(a)<=3 else re.sub(r'(?<=\d)(?=(\d\d)+$)',',',a[:-3])+','+a[-3:]
    return s+('' if r.random()<.35 else '.'+b)
def invoice(r):
    D=lambda n:''.join(r.choice('0123456789') for _ in range(n)); U=lambda n:''.join(r.choice('ABCDEFGHIJKLMNOPQRSTUVWXYZ') for _ in range(n)); cur=r.choice(['₹','₹ ','Rs. ','Rs ','INR ','रु. ','']) 
    date=r.choice([f'{r.randint(1,31):02}/{r.randint(1,12):02}/{r.randint(1990,2030)}',f'{r.randint(1,31)}-{r.randint(1,12)}-{r.randint(10,30)}',f"{r.randint(1,31):02} {r.choice('Jan Feb Mar Apr May Jun Jul Aug Sep Oct Nov Dec'.split())} {r.randint(2000,2030)}",f'{r.randint(1,31):02}.{r.randint(1,12):02}.{r.randint(2000,2030)}'])
    K='Total|Grand Total|Sub Total|Amount|CGST @ 9%|SGST @ 9%|IGST 18%|Discount|Balance Due|Net Payable|Round Off|Taxable Value|Rate|MRP|Advance|कुल|कुल राशि|योग|राशि|बकाया|छूट|मूल्य|जमा|नकद|शेष राशि'.split('|')
    return r.choice([lambda:cur+money(r),lambda:f'{r.choice(K)}{r.choice([" ",": "," : "," - "])}{cur}{money(r)}',lambda:r.choice(['Date: ','दिनांक: ','Dt. ','','तारीख ','Due Date: '])+date,
     lambda:r.choice(['GSTIN: ','GSTIN/UIN: ','GST No. ',''])+f'{r.randint(1,37):02}{U(5)}{D(4)}{U(1)}{r.randint(1,9)}Z{r.choice("0123456789ABCDEFGH")}',lambda:r.choice(['Invoice No. ','Bill No: ','बिल नं. ','Inv# ','क्रमांक '])+r.choice([D(4),U(3)+'/'+D(2)+'-'+D(2)+'/'+D(4),U(2)+D(6)]),
     lambda:r.choice(['Mob: ','Ph. ','मो. ','Phone: ','+91 ',''])+r.choice('6789')+D(9),lambda:f'{r.randint(1,40)} {r.randint(1,500)} {r.choice(["Pcs","Kg","Nos","kg","किलो","नग","Ltr","Box"])} {money(r)} {money(r)}',lambda:f'HSN {D(r.choice([4,6,8]))}',lambda:D(r.randint(1,12)),
     lambda:U(4)+'0'+D(6),lambda:f'{r.randint(0,99)}.{r.randint(0,99):02}%',lambda:f'{r.randint(1,12)}:{r.randint(0,59):02} {r.choice(["AM","PM","am","pm","बजे"])}',lambda:''.join(r.choice('०१२३४५६७८९') for _ in range(r.randint(1,8))),lambda:f'{U(1).lower()}{D(3)}@{r.choice(["gmail.com","yahoo.co.in","outlook.com"])}',lambda:f'www.{U(6).lower()}.{r.choice(["com","in","co.in","org"])}'])()
def seg(r,L):
    s=r.choice(L).split(); n=min(len(s),r.choice([1,1,2,2,3,3,4,5,6,7,8,9,10])); i=r.randint(0,len(s)-n); t=' '.join(s[i:i+n])
    while len(t)>75: t=t.rsplit(' ',1)[0] if ' ' in t else t[:75]
    return t
def paper(r,h,w,dark=False):
    b=r.uniform(20,90) if dark else r.uniform(150,255); g=np.full((h,w),b,np.float32)
    if r.random()<.6: g+=np.linspace(-1,1,w)[None]*r.uniform(-35,35)+np.linspace(-1,1,h)[:,None]*r.uniform(-20,20)
    if r.random()<.4: g+=cv2.resize(np.random.normal(0,r.uniform(2,10),(max(2,h//8),max(2,w//8))).astype(np.float32),(w,h),interpolation=cv2.INTER_CUBIC)
    return g
def degrade(r,im,strong=1.):
    h,w=im.shape
    if r.random()<.55*strong:
        lim=min(6,float(np.degrees(np.arctan(.22*h/max(w,1))))); a=r.uniform(-lim,lim); sh=r.uniform(-.25,.25) if r.random()<.5 else 0; M=np.float32([[1,sh,-sh*h/2],[0,1,0]]); R=cv2.getRotationMatrix2D((w/2,h/2),a,1); R=(np.vstack([R,[0,0,1]])@np.vstack([M,[0,0,1]]))[:2]; im=cv2.warpAffine(im,R,(w,h),flags=cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE)
    if r.random()<.25*strong:
        y,x=np.mgrid[0:h,0:w].astype(np.float32); A=r.uniform(.5,h*.05); P=r.uniform(1.5,6)*h; f=r.uniform(0,6.3); im=cv2.remap(im,x+A*np.sin(y/h*3+f),y+A*np.sin(2*np.pi*x/P+f),cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE)
    if r.random()<.35*strong:
        s=r.uniform(.3,.85); s=max(s,16/h); im=cv2.resize(cv2.resize(im,(max(4,int(w*s)),max(4,int(h*s))),interpolation=cv2.INTER_AREA),(w,h),interpolation=r.choice([cv2.INTER_LINEAR,cv2.INTER_CUBIC]))
    if r.random()<.35*strong:
        if r.random()<.6: im=cv2.GaussianBlur(im,(0,0),r.uniform(.4,h*.028))
        else:
            k=r.randint(2,max(3,h//14)); K=np.zeros((k,k),np.float32); cv2.line(K,(0,r.randint(0,k-1)),(k-1,r.randint(0,k-1)),1); im=cv2.filter2D(im,-1,K/K.sum(),borderType=cv2.BORDER_REPLICATE)
    if r.random()<.45: im=im+np.random.normal(0,r.uniform(2,16)*strong,im.shape)
    if r.random()<.35: im=(im-128)*r.uniform(.45,1.25)+128+r.uniform(-30,30)
    im=np.clip(im,0,255).astype(np.uint8)
    if r.random()<.4: im=cv2.imdecode(cv2.imencode('.jpg',im,[1,r.randint(18,75)])[1],0)
    return im
_c={}
def font(p,s):
    k=(p,s)
    if k not in _c:
        if len(_c)>400: _c.clear()
        f=ImageFont.truetype(p,s,layout_engine=ImageFont.Layout.RAQM)
        _c[k]=f
    return _c[k]
def render(r,text,fp,deco=True):
    s=r.randint(34,58); f=font(fp,s); 
    try:
        if r.random()<.5 and f.get_variation_axes(): f.set_variation_by_axes([r.uniform(a['minimum'],a['maximum']) if a['name'] in(b'Weight',b'Width','Weight','Width') else a['default'] for a in f.get_variation_axes()])
    except Exception: pass
    x0,y0,x1,y1=f.getbbox(text); 
    if x1-x0<4 or y1-y0<4 or x1-x0>6000: return None
    pl,pr,pt,pb=[r.randint(1,int(s*.35)) for _ in range(4)]; w,h=x1-x0+pl+pr,y1-y0+pt+pb
    m=Image.new('L',(w,h),0); d=ImageDraw.Draw(m); d.text((pl-x0,pt-y0),text,fill=255,font=f)
    if deco and r.random()<.12:   # bits of neighbouring lines
        for yy in (-int(s*.95)-y0+pt-r.randint(0,8), h-r.randint(2,int(s*.25))):
            if r.random()<.6: d.text((r.randint(-60,10),yy if yy<0 else yy-y0),text[::1][::-1] if text.isascii() else text,fill=255,font=f)
    a=np.asarray(m,np.float32)/255
    if r.random()<.2: K=np.ones((2,2),np.uint8); a=cv2.dilate(a,K) if r.random()<.6 else cv2.erode(a,K)
    dark=r.random()<.07; bg=paper(r,h,w,dark); ink=(r.uniform(180,255) if dark else r.uniform(0,95))
    if r.random()<.15: a=a*(1-np.clip(cv2.resize(np.random.rand(max(2,h//6),max(2,w//6)).astype(np.float32),(w,h)),0,1)*r.uniform(.2,.7))
    im=bg*(1-a)+ink*a
    if deco: rules(r,im,s)
    return im
def rules(r,im,s):
    h,w=im.shape
    if r.random()<.16: y=r.randint(int(h*.72),h-1); cv2.line(im,(0,y),(w,y+r.randint(-2,2)),r.uniform(40,190),r.randint(1,2))
    if r.random()<.05: x=r.choice([r.randint(0,5),w-1-r.randint(0,5)]); cv2.line(im,(x,0),(x,h),r.uniform(20,150),r.randint(1,3))
    if r.random()<.03: cv2.line(im,(r.randint(0,w//2),r.randint(0,h)),(r.randint(w//2,w),r.randint(0,h)),r.uniform(80,190),r.randint(1,3))
CH=set(open('data/charset.txt').read().rstrip('\n')) if os.path.exists('data/charset.txt') else None
def job(a):
    i,n=a; r=random.Random(1000+i); np.random.seed(1000+i); cv2.setNumThreads(1); F=fonts(); hi=open('data/hi.txt').read().split('\n')[:-1]; en=open('data/en.txt').read().split('\n')[:-1]; W=Writer(f'data/shards/syn_{i:03}'); k=0
    while k<n:
        z=r.random()
        if z<.42: t,g,kd=seg(r,hi),F['hi'],'print_hi'
        elif z<.50: t,g,kd=seg(r,hi),F['hihand'],'font_hi'
        elif z<.70: t,g,kd=seg(r,en),F['en'],'print_en'
        elif z<.80: t,g,kd=seg(r,en),F['enhand'],'font_en'
        elif z<.92: t=invoice(r); g=F['hi'] if any('\u0900'<=c<='\u097f' for c in t) or r.random()<.4 else (F['en'] if r.random()<.8 else F['enhand']); kd='invoice'
        elif z<.97: p=[seg(r,hi)[:36].strip(),seg(r,en)[:36].strip()]; r.shuffle(p); t,g,kd=' '.join(p),F['hi'],'mixed'
        else: t=''.join(r.choice('abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789-/.,:;()&%#@+=*!?\'"_') for _ in range(r.randint(2,14))); g,kd=F['en'],'random'
        if kd in('print_en','font_en') and r.random()<.12: t=t.upper()
        t=unicodedata.normalize('NFC',re.sub(r'\s+',' ',t)).strip()
        if not t or (CH and not set(t)<=CH): continue
        for _ in range(6):
            fp,cm=r.choice(g)
            if all(ord(c) in cm or c==' ' for c in t): break
        else: continue
        try: im=render(r,t,fp)
        except Exception: continue
        if im is None or im.shape[1]/im.shape[0]*48>1600: continue
        W.add(degrade(r,im),t,kd,r.randint(70,92)); k+=1
    return W.close()

if __name__=='__main__':
    from multiprocessing import Pool
    a,b,n,p=map(int,sys.argv[1:5])
    with Pool(p) as P:
        for i,x in enumerate(P.imap_unordered(job,[(i,n) for i in range(a,b)])): print(i,x,flush=True)
