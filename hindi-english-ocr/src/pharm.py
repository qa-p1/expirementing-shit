"""real Indian GST bills (photos and scans, pen marks on top): is every hand-checked line found, with its amount and quantity in the same row? usage: pharm.py ONNX PART PARTS | --sum NAME"""
import sys,json,glob,os,re;sys.path.insert(0,'src')
if sys.argv[1]=='--sum':
    R=[x for f in glob.glob(f'out/pharm_{sys.argv[2]}_*.json') for x in json.load(open(f))];n=len(R);print(f"{sys.argv[2]:10} real bills {len({r[0] for r in R})}, lines {n}: name found {100*sum(r[1] for r in R)/n:.0f}% | amount found {100*sum(r[2] for r in R)/n:.0f}% | name, amount and quantity in one row {100*sum(r[3] for r in R)/n:.0f}%");sys.exit()
import cv2;from minipini import *;from rapidfuzz import fuzz
o,a,p=sys.argv[1],int(sys.argv[2]),int(sys.argv[3]);M=MiniPini(o,threads=1);D=[json.loads(l) for f in('holdout','blind') for l in open(f'data/raw/pharm/{f}.jsonl',encoding='utf8')];O=[]
for d in D[a::p]:
    r=M.scan(cv2.imread('data/raw/pharm/'+d['image']));W=[' '.join(g.text for g in x) for x in group_rows(r['segs'])];N=[[float(v.replace(',','')) for v in re.findall(r'\d[\d,]*\.?\d*',w) if v.replace(',','').count('.')<2] for w in W]
    for q in d['required']:
        b=q['brand'].lower();ok=lambda w:fuzz.partial_ratio(b,w.lower())>=80;am=lambda v:any(abs(x-round(y,2))<.011 for x in v for y in q['amounts']) if q['amounts'] else True
        O.append([d['id'],int(any(ok(w) for w in W)),int(any(am(v) for v in N)),int(any(ok(w) and am(v) and (q['qty'] is None or any(abs(x-q['qty'])<.01 for x in v)) for w,v in zip(W,N)))])
json.dump(O,open(f"out/pharm_{os.path.basename(o)[:-5]}_{a}.json",'w'));print('done',a,len(O),flush=True)
