"""runs the browser reader on real test pictures and compares with the desktop version. usage: test.py MODEL"""
import sys,json,threading,http.server,functools,base64,re;from playwright.sync_api import sync_playwright
sys.path.insert(0,'src')
H=functools.partial(http.server.SimpleHTTPRequestHandler,directory='web/site')
class Q(H.func):
    def __init__(s,*a,**k): super().__init__(*a,directory='web/site',**k)
    def log_message(s,*a): pass
s=http.server.ThreadingHTTPServer(('127.0.0.1',8777),Q);threading.Thread(target=s.serve_forever,daemon=True).start()
JS="""async([u,m])=>{const im=await createImageBitmap(await(await fetch(u)).blob()),c=new OffscreenCanvas(im.width,im.height),x=c.getContext('2d');x.drawImage(im,0,0);const d=x.getImageData(0,0,im.width,im.height);window.W=window.W||new Worker('worker.js');return await new Promise((ok,no)=>{W.onmessage=e=>{if(e.data.type==='done')ok(e.data.result);if(e.data.type==='error')no(e.data.message)};W.onerror=e=>no('worker '+e.message);W.postMessage({id:1,w:im.width,h:im.height,buf:d.data.buffer,model:m})})}"""
if __name__=='__main__':
    with sync_playwright() as p:
        b=p.chromium.launch(executable_path='/opt/pw-browsers/chromium',args=['--no-sandbox']);g=b.new_page();g.goto('http://127.0.0.1:8777/chars.txt')
        for f in sys.argv[2:]:
            d='data:image/jpeg;base64,'+base64.b64encode(open(f,'rb').read()).decode();r=g.evaluate(JS,[d,sys.argv[1]]);print('==',f,'lines',r['lines'],'turned',r['turned'],round(r['ms']/1000,1),'s','unsure',r['unsure'][:6])
            for k in r['blocks'][:30]: print('  ',k['type'],k.get('rows') or k['text'])
