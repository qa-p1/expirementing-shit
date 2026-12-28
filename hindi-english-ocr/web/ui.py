"""click through the page on a phone screen: every reader on one photo, flipping back, and an edit that must survive. usage: ui.py PHOTO"""
import sys,threading,http.server;from playwright.sync_api import sync_playwright
class Q(http.server.SimpleHTTPRequestHandler):
    def __init__(s,*x,**k): super().__init__(*x,directory='web/site',**k)
    def log_message(s,*x): pass
threading.Thread(target=http.server.ThreadingHTTPServer(('127.0.0.1',8791),Q).serve_forever,daemon=True).start()
with sync_playwright() as p:
    b=p.chromium.launch(executable_path='/opt/pw-browsers/chromium',args=['--no-sandbox']);g=b.new_page(viewport=dict(width=390,height=844),color_scheme='dark');E=[];g.on('pageerror',lambda e:E.append(str(e)));g.goto('http://127.0.0.1:8791/index.html');g.wait_for_timeout(600);g.screenshot(path='out/ui0.png');done=lambda:g.wait_for_function("!document.getElementById('wait').classList.contains('on')&&!document.getElementById('m-fast').disabled",timeout=45000)
    g.check('#m-fast',force=True);g.set_input_files('#file',sys.argv[1]);g.wait_for_timeout(300);done();print(g.inner_text('#info'));g.evaluate("document.querySelector('#out p').textContent='MY FIX'")
    for m in('best','max'): g.check('#m-'+m,force=True);g.wait_for_timeout(200);done();print(g.inner_text('#info'))
    g.check('#m-fast',force=True);g.wait_for_timeout(200);print('back on fast:',g.inner_text('#info'),'| edit kept:','MY FIX' in g.inner_text('#out'),'| overflow',g.evaluate('document.documentElement.scrollWidth-innerWidth'),'errors',E);g.screenshot(path='out/ui1.png');g.set_viewport_size(dict(width=1180,height=800));g.wait_for_timeout(200);g.screenshot(path='out/ui2.png')
