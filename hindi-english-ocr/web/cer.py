"""letters wrong on whole pages with the phone version. usage: cer.py MODEL PORT TRUTH PHOTO.."""
import sys,re,base64,threading,http.server;from playwright.sync_api import sync_playwright;from rapidfuzz.distance import Levenshtein as L
m,port,T=sys.argv[1],int(sys.argv[2]),' '.join(open(sys.argv[3]).read().split());JS=re.search(r'JS="""(.*?)"""',open('web/test.py').read(),re.S).group(1)
class Q(http.server.SimpleHTTPRequestHandler):
    def __init__(s,*x,**k): super().__init__(*x,directory='web/site',**k)
    def log_message(s,*x): pass
threading.Thread(target=http.server.ThreadingHTTPServer(('127.0.0.1',port),Q).serve_forever,daemon=True).start()
with sync_playwright() as p:
    g=p.chromium.launch(executable_path='/opt/pw-browsers/chromium',args=['--no-sandbox']).new_page();g.goto(f'http://127.0.0.1:{port}/chars.txt')
    for f in sys.argv[4:]: r=g.evaluate(JS,['data:image/jpeg;base64,'+base64.b64encode(open(f,'rb').read()).decode(),m]);t=' '.join(r['text'].split());print(f.split('/')[-1],'pieces',r['lines'],'| letters wrong',round(100*L.distance(t,T)/len(T),1),'%',[b['type'] for b in r['blocks']],flush=True)
