"""same 24 bills as src/feat_eval.py, read by the phone version. usage: feat.py MODEL PART PARTS"""
import sys,json,base64,re,cv2,functools,threading,http.server;sys.path.insert(0,'src');from common import norm;from playwright.sync_api import sync_playwright
m,a,b=sys.argv[1],int(sys.argv[2]),int(sys.argv[3]);G=json.load(open('data/inv/gt.json'));sq=lambda s:re.sub(r'\s','',norm(str(s or '')));JS=re.search(r'JS="""(.*?)"""',open('web/test.py').read(),re.S).group(1)
class Q(http.server.SimpleHTTPRequestHandler):
    def __init__(s,*x,**k): super().__init__(*x,directory=__import__('os').environ.get('SITE','web/site'),**k)
    def log_message(s,*x): pass
P=8800+a;threading.Thread(target=http.server.ThreadingHTTPServer(('127.0.0.1',P),Q).serve_forever,daemon=True).start();R=[]
with sync_playwright() as p:
    g_=p.chromium.launch(executable_path='/opt/pw-browsers/chromium',args=['--no-sandbox']).new_page();g_.goto(f'http://127.0.0.1:{P}/chars.txt')
    for i in range(a,24,b):
        r=g_.evaluate(JS,['data:image/jpeg;base64,'+base64.b64encode(open(f'data/inv/{i:02}.jpg','rb').read()).decode(),m]);f=r.get('bill') or {};g=G[i];n=(len(g)-23)//6;body=g[:6*n];g=g[6*n:];rows=[g[7:13]]+[body[6*j:6*j+6] for j in range(n)];T=max([k['rows'] for k in r['blocks'] if k['type']=='table'],key=len,default=[])
        num=lambda t:float(re.sub(r'[^\d.]','',t))
        R.append([sum(j<len(T) and c<len(T[j]) and sq(T[j][c])==sq(rows[j][c]) for j in range(n+1) for c in range(6)),6*(n+1),int(len(T)==n+1 and len(T[0])==6),int(f.get('total')==num(g[-3])) if re.search(r'\d',g[-3]) else 0,int(sq(f.get('gstin'))==sq(g[2].split(':')[1])),int(f.get('date')==g[4].split(': ')[1]),int(sq(f.get('shop'))==sq(g[0])),int(f.get('phone')==g[6].split(': ')[1]),r['ms']/1000,i])
json.dump(R,open(f'out/webfeat{__import__("os").environ.get("TAG","")}_{a}.json','w'))
