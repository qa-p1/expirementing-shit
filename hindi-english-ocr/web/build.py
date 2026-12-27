"""put the reader's own result for the sample into the page. usage: build.py MODEL"""
import sys,json,base64,re,threading,http.server;from playwright.sync_api import sync_playwright
JS=re.search(r'JS="""(.*?)"""',open('web/test.py').read(),re.S).group(1)
class Q(http.server.SimpleHTTPRequestHandler):
    def __init__(s,*x,**k): super().__init__(*x,directory='web/site',**k)
    def log_message(s,*x): pass
threading.Thread(target=http.server.ThreadingHTTPServer(('127.0.0.1',8790),Q).serve_forever,daemon=True).start()
with sync_playwright() as p:
    b=p.chromium.launch(executable_path='/opt/pw-browsers/chromium',args=['--no-sandbox']);g=b.new_page();g.goto('http://127.0.0.1:8790/chars.txt');r=g.evaluate(JS,['data:image/jpeg;base64,'+base64.b64encode(open('web/site/sample.jpg','rb').read()).decode(),sys.argv[1]])
    r['blocks']=[{k:v for k,v in x.items() if k in('type','text','parts','rows','level')} for x in r['blocks']];r['ms']=round(r['ms']);r['sample']=True;r.pop('text',None);h=open('web/site/index.html',encoding='utf8').read()
    h=re.sub(r'/\*SAMPLE\*/.*?/\*END\*/',lambda m:'/*SAMPLE*/'+json.dumps(r,ensure_ascii=False).replace('<','\\u003c')+'/*END*/',h,flags=re.S);open('web/site/index.html','w',encoding='utf8').write(h);E=[]
    for n,w,ht in(('phone',390,844),('wide',1180,860)):
        q=b.new_page(viewport=dict(width=w,height=ht));q.on('pageerror',lambda e:E.append(str(e)));q.goto('http://127.0.0.1:8790/index.html');q.wait_for_timeout(700);q.screenshot(path=f'out/app_{n}.png',full_page=True);print(n,'sideways overflow',q.evaluate('document.documentElement.scrollWidth-innerWidth'))
    q.set_input_files('#file','data/inv/06.jpg');q.wait_for_timeout(600);q.screenshot(path='out/app_wait.png');q.wait_for_function("!document.getElementById('wait').classList.contains('on')",timeout=45000);q.screenshot(path='out/app_done.png');print('scan through the page:',q.inner_text('#info'),'|',q.inner_text('#sum').replace('\n',' ')[:300],'errors',E)
