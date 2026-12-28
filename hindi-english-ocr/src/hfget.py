"""copy a public Hugging Face dataset to disk. usage: hfget.py REPO DIR [ONLY-REGEX]"""
import sys,os,re,json,urllib.request,urllib.parse;from concurrent.futures import ThreadPoolExecutor
r,d=sys.argv[1:3];x=re.compile(sys.argv[3] if len(sys.argv)>3 else '.');F=[f['rfilename'] for f in json.load(urllib.request.urlopen(f'https://huggingface.co/api/datasets/{r}',timeout=60))['siblings'] if x.search(f['rfilename'])];D=os.path.abspath(d)
def one(f):
    o=os.path.abspath(os.path.join(D,f))
    if not o.startswith(D+os.sep) or os.path.exists(o): return 1
    os.makedirs(os.path.dirname(o),exist_ok=True)
    for _ in range(6):
        try:
            b=urllib.request.urlopen(f'https://huggingface.co/datasets/{r}/resolve/main/'+urllib.parse.quote(f),timeout=90).read();open(o,'wb').write(b);return 1
        except Exception: pass
    return 0
with ThreadPoolExecutor(12) as e: n=list(e.map(one,F))
print(r,sum(n),'of',len(F),'files')
