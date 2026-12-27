"""share of invoice cells read perfectly; number cells reported separately"""
import sys; sys.path.insert(0,'src'); from common import *; import json,re,subprocess,os; from concurrent.futures import ThreadPoolExecutor
G=json.load(open('data/inv/gt.json')); m=sys.argv[1]; n=len(G); sq=lambda s:re.sub(r'\s+','',norm(s))
def tess(i): r=subprocess.run(['tesseract',f'data/inv/{i:02}.jpg','-','--tessdata-dir','data/tess','-l','hin+eng','--psm','4'],capture_output=True,env={**os.environ,'OMP_THREAD_LIMIT':'1'}); return r.stdout.decode()
if m=='tesseract':
    with ThreadPoolExecutor(3) as e: T=list(e.map(tess,range(n)))
else:
    from ocr import *; from onnx_rec import hub; r=hub(m) if os.path.exists(f'models/{m}/inference.yml') else __import__('ourrec').Our(m); o=OCR(r,Detector(f'models/{sys.argv[2] if len(sys.argv)>2 else "PP-OCRv6_tiny_det"}/inference.onnx',side=1280)); T=[o.text(cv2.imread(f'data/inv/{i:02}.jpg')) for i in range(n)]
a=[0,0];u=[0,0]; miss=[]
for i in range(n):
    S=sq(T[i])
    for c in G[i]:
        ok=sq(c) in S; q=u if re.fullmatch(r'[₹\s\d.,/]+',c) and len(sq(c))>=4 else a; q[0]+=ok; q[1]+=1
        if not ok and len(miss)<12: miss.append(c)
json.dump(T,open(f'out/inv_{os.path.basename(m)}.json','w'),ensure_ascii=False); print('INVOICE',m,f'text cells {100*a[0]/a[1]:.1f}% ({a[1]})  number cells {100*u[0]/u[1]:.1f}% ({u[1]})',miss)
