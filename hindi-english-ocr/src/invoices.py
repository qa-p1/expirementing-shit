"""Realistic Hindi/English invoices rendered in Chromium, then turned into phone photos. Ground truth = every cell's text."""
import random,json,sys,cv2,numpy as np,glob,os
from playwright.sync_api import sync_playwright
r=random.Random(77); np.random.seed(77)
IT=[('Basmati Rice 5kg','बासमती चावल 5 किलो'),('Mustard Oil 1L','सरसों का तेल 1 लीटर'),('Copper Wire 90m','तांबे का तार 90 मीटर'),('LED Bulb 9W','एलईडी बल्ब 9W'),('School Notebook','स्कूल कॉपी'),('Cement Bag 50kg','सीमेंट बोरी 50 किलो'),('PVC Pipe 2 inch','पीवीसी पाइप 2 इंच'),('Tea Powder 500g','चाय पत्ती 500 ग्राम'),('Steel Rod 12mm','स्टील सरिया 12mm'),('Wall Paint White','दीवार पेंट सफेद'),('Sugar','चीनी'),('Wheat Flour 10kg','गेहूं का आटा 10 किलो'),('Printer Ink','प्रिंटर स्याही'),('Door Handle','दरवाजे का हैंडल')]
SH=[('Sharma Traders','शर्मा ट्रेडर्स'),('Gupta Electricals','गुप्ता इलेक्ट्रिकल्स'),('Verma Hardware Store','वर्मा हार्डवेयर स्टोर'),('New India Stationers','न्यू इंडिया स्टेशनर्स'),('Kisan Kirana Bhandar','किसान किराना भंडार')]
AD=[('Main Market, Ludhiana, Punjab 141001','मुख्य बाजार, लुधियाना, पंजाब 141001'),('Station Road, Kanpur, UP 208001','स्टेशन रोड, कानपुर, उ.प्र. 208001'),('MG Road, Indore, MP 452001','एम.जी. रोड, इंदौर, म.प्र. 452001')]
NM=[('Rajesh Kumar','राजेश कुमार'),('Sunita Devi','सुनीता देवी'),('Amit Singh','अमित सिंह'),('Pooja Yadav','पूजा यादव')]
def inr(v): a,b=f'{v:.2f}'.split('.'); 
def inr(v):
    a,b=f'{v:.2f}'.split('.'); h,t=a[:-3],a[-3:]; g=[]
    while len(h)>2: g.insert(0,h[-2:]); h=h[:-2]
    if h: g.insert(0,h)
    return ','.join(g+[t])+'.'+b
def page(i):
    hi=i%2; p=lambda x:x[hi]; D=lambda n:''.join(r.choice('0123456789') for _ in range(n)); U=lambda n:''.join(r.choice('ABCDEFGHJKLMNPQRSTUVWXYZ') for _ in range(n)); ff=r.choice(['FreeSans','FreeSerif','GF1','GF2','GF3']); cell=[]
    def c(t,tag='span',st=''): cell.append(t); return f'<{tag} style="{st}">{t}</{tag}>'
    L=lambda e,h:h if hi else e; rows='';tot=0
    for k,x in enumerate(r.sample(IT,r.randint(4,9))):
        q=r.randint(1,40); pr=r.choice([r.randint(10,900),r.randint(1000,9000)/2]); a=q*pr; tot+=a; rows+='<tr>'+''.join(c(t,'td','text-align:'+al) for t,al in((str(k+1),'center'),(p(x),'left'),(D(4),'center'),(str(q),'right'),(inr(pr),'right'),(inr(a),'right')))+'</tr>'
    tax=round(tot*.09,2); g=f'{r.randint(1,37):02}{U(5)}{D(4)}{U(1)}1Z{r.choice("0123456789ABCDEF")}'; b=r.choice(['1px solid #333','1px solid #999','0']); 
    h=f'''<html><head><style>@font-face{{font-family:GF1;src:url(file://{F[0]})}}@font-face{{font-family:GF2;src:url(file://{F[1]})}}@font-face{{font-family:GF3;src:url(file://{F[2]})}}
    body{{font-family:{ff},FreeSans;width:900px;padding:34px;margin:0;font-size:{r.randint(16,20)}px;background:#fff;color:#1a1a1a}}td,th{{border:{b};padding:7px 9px}}table{{border-collapse:collapse;width:100%;margin:16px 0}}.r{{display:flex;justify-content:space-between;margin:7px 0}}</style></head><body>
    <div style="text-align:center">{c(p(r.choice(SH)),'div','font-size:34px;font-weight:bold')}{c(p(r.choice(AD)),'div')}{c('GSTIN: '+g,'div','margin-top:5px')}</div><hr>
    <div class=r>{c(L('Invoice No: ','बिल नं: ')+U(2)+'/'+D(4))}{c(L('Date: ','दिनांक: ')+f'{r.randint(1,28):02}/{r.randint(1,12):02}/{r.randint(2019,2026)}')}</div><div class=r>{c(L('Name: ','नाम: ')+p(r.choice(NM)))}{c(L('Mobile: ','मोबाइल: ')+r.choice('6789')+D(9))}</div>
    <table><tr>{''.join(c(t,'th') for t in L(('No.','Item','HSN','Qty','Rate','Amount'),('क्र.','विवरण','HSN','मात्रा','दर','राशि')))}</tr>{rows}</table>
    <div style="width:46%;margin-left:auto">{''.join('<div class=r>'+c(a,'span','font-weight:'+w)+c(v,'span','font-weight:'+w)+'</div>' for a,v,w in((L('Sub Total','उप योग'),inr(tot),'400'),('CGST 9%',inr(tax),'400'),('SGST 9%',inr(tax),'400'),(L('Grand Total','कुल राशि'),'₹ '+inr(tot+2*tax),'700')))}</div>
    <div class=r style="margin-top:30px">{c(L('Thank you for your business!','धन्यवाद! फिर पधारें।'))}{c(L('Authorised Signatory','अधिकृत हस्ताक्षर'))}</div></body></html>'''
    return h,cell
def photo(im):
    H,W=im.shape[:2]; m=60; bg=np.full((H+2*m,W+2*m,3),(r.randint(40,110),r.randint(50,120),r.randint(60,140)),np.float32); j=lambda:r.uniform(-.03,.03); P=np.float32([[m,m],[m+W,m],[m+W,m+H],[m,m+H]]); Q=P+np.float32([[j()*W,j()*H] for _ in range(4)]); T=cv2.getPerspectiveTransform(np.float32([[0,0],[W,0],[W,H],[0,H]]),Q); o=cv2.warpPerspective(im,T,(W+2*m,H+2*m),flags=cv2.INTER_AREA,borderMode=cv2.BORDER_CONSTANT,borderValue=(-1,-1,-1)) if 0 else cv2.warpPerspective(im.astype(np.float32),T,(W+2*m,H+2*m)); k=cv2.warpPerspective(np.ones((H,W),np.float32),T,(W+2*m,H+2*m))[...,None]; o=o*np.float32([r.uniform(.8,.97),r.uniform(.88,1),r.uniform(.9,1)])+bg*(1-k)
    h,w=o.shape[:2]; y,x=np.mgrid[0:h,0:w].astype(np.float32); a=r.uniform(0,6.28); s=(np.cos(a)*x/w+np.sin(a)*y/h); o*=(1-r.uniform(.1,.45)*(s-s.min())/(s.max()-s.min()))[...,None]; e=r.uniform(.2,.8)*w+(y-h/2)*r.uniform(-.6,.6); o*=(1-r.uniform(0,.35)/(1+np.exp(-(x-e)/25)))[...,None]
    o=cv2.GaussianBlur(o,(0,0),r.uniform(.4,1.15)); o+=np.random.normal(0,r.uniform(2,8),o.shape); return cv2.imdecode(cv2.imencode('.jpg',np.clip(o,0,255).astype(np.uint8),[1,r.randint(45,85)])[1],1)
if __name__=='__main__':
    F=[os.path.abspath(glob.glob(f'data/fonts/gf/ofl/{d}/*egular*.ttf')[0]) for d in('hind','mukta','tirodevanagarihindi')]; J=[]
    with sync_playwright() as pw:
        b=pw.chromium.launch(executable_path='/opt/pw-browsers/chromium',args=['--no-sandbox','--allow-file-access-from-files']); q=b.new_page(viewport=dict(width=970,height=1200))
        for i in range(24): h,c=page(i); open('data/inv/t.html','w').write(h); q.goto('file://'+os.path.abspath('data/inv/t.html')); q.wait_for_timeout(60); im=cv2.imdecode(np.frombuffer(q.screenshot(full_page=True),np.uint8),1); cv2.imwrite(f'data/inv/{i:02}.jpg',photo(im)); J.append(c)
    json.dump(J,open('data/inv/gt.json','w'),ensure_ascii=False)
