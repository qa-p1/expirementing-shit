"""Let a big open vision model read line pictures. usage: teach.py IN.parquet OUT.json MODEL URL [parallel] ; IN needs png (bytes) and may have text,set"""
import sys,json,base64,time,re,collections,threading,io,urllib.request;from concurrent.futures import ThreadPoolExecutor;import pyarrow.parquet as pq,numpy as np,cv2
inp,out,model,url=sys.argv[1:5];par=int(sys.argv[5]) if len(sys.argv)>5 else 32
P='Transcribe the handwriting in this image exactly as written, on one line. Keep the writer\'s spelling, capitals, punctuation, digits and spacing as they are; do not correct or translate anything. The text is English or Hindi (Devanagari). Crossed-out words are left out. If rows above or below are cut off, ignore them. Answer with the transcription only.'
T=pq.read_table(inp).to_pydict();n=len(T['png'])
def pic(b):
    im=cv2.imdecode(np.frombuffer(b,np.uint8),1);h,w=im.shape[:2];s=min(max(64/h,1) if h<64 else 96/h if h>96 else 1,2000/w*1.);im=cv2.resize(im,(max(32,int(w*s)),max(32,int(h*s))),interpolation=cv2.INTER_AREA if s<1 else cv2.INTER_CUBIC);p=int(.12*im.shape[0]);im=cv2.copyMakeBorder(im,p,p,p,p,cv2.BORDER_REPLICATE);return base64.b64encode(cv2.imencode('.jpg',im,[1,93])[1].tobytes()).decode()
def ask(i):
    q=dict(model=model,temperature=0,max_tokens=160,logprobs=True,messages=[dict(role='user',content=[dict(type='image_url',image_url=dict(url='data:image/jpeg;base64,'+pic(T['png'][i]))),dict(type='text',text=P)])],chat_template_kwargs=dict(enable_thinking=False))
    for k in range(4):
        try:
            r=json.load(urllib.request.urlopen(urllib.request.Request(url+'/v1/chat/completions',json.dumps(q).encode(),{'Content-Type':'application/json'}),timeout=300))['choices'][0];l=[x['logprob'] for x in ((r.get('logprobs') or {}).get('content') or [])]
            return ' '.join((r['message']['content'] or '').split()),(sum(l)/len(l) if l else None),(min(l) if l else None)
        except Exception as e:
            if k==3:return 'ERR '+str(e)[:80],None,None
            time.sleep(2)
t=time.time()
with ThreadPoolExecutor(par) as e:R=list(e.map(ask,range(n)))
dt=time.time()-t;json.dump(R,open(out,'w'),ensure_ascii=False);print(f'{n} pictures {dt:.0f}s = {n/dt:.1f}/s | errors',sum(x[0].startswith('ERR') for x in R))
if 'text' in T:
    try:
        sys.path.insert(0,'/content/ocr/src');sys.path.insert(0,'src');from common import score;by=collections.defaultdict(list)
        for x,a,s in zip(R,T['text'],T['set']):by[s].append((x[0],a))
        for s,z in by.items():print(s,len(z),score([a for a,b in z],[b for a,b in z]))
        print([ (R[i][0][:60],T['text'][i][:60]) for i in range(0,n,max(1,n//14))])
    except Exception as e:print('score later',repr(e)[:200])
