"""every test item, read the way the finished scanner reads (padding + dictionary). usage: final_eval.py ONNX PART PARTS | final_eval.py --sum NAME"""
import sys,json,glob,time;sys.path.insert(0,'src');from common import score
S=('hand_hi_wild','hand_hi_clean','print_hi_word','hand_en_wild')
if sys.argv[1]=='--sum':
    R=[json.load(open(f)) for f in glob.glob(f'out/fe_{sys.argv[2]}_*.json')];z=[];ms=[m for r in R for m in r['ms']]
    for s in S:
        for k in(1,0): O=[x for r in R for x in r[s]];q=score([x[k] for x in O],[x[2] for x in O]);z.append(f"{s if k else ' plain'} {q['CER']}/{float(q['exact'])}"+(f" n={len(O)}" if k else ''))
    print(sys.argv[2],' | '.join(z),f'| {sorted(ms)[len(ms)//2]:.0f} ms per line (median)');sys.exit()
import cv2,numpy as np,pyarrow.parquet as pq;from minipini import Reader;from ourrec import Our
o,a,b=sys.argv[1],int(sys.argv[2]),int(sys.argv[3]);W=Reader(o,'exp/words.bin',1);P=Reader(o,None,1);R=dict(ms=[])
for s in S:
    t=pq.read_table(f'data/test/{s}.parquet').to_pydict();R[s]=[]
    for i in range(a,min(1000,len(t['text'])),b): im=cv2.imdecode(np.frombuffer(t['png'][i],np.uint8),0);t0=time.time();w=W(im)[0];R['ms'].append(1000*(time.time()-t0));R[s].append((P(im)[0] if W.lex else w,w,t['text'][i]))
json.dump(R,open(f"out/fe_{o.split('/')[-1][:-5]}_{a}.json",'w'),ensure_ascii=False)
