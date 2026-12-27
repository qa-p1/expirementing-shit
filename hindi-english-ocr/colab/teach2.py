"""Score one vision model as a transcriber on test sets. usage: teach.py model set1,set2 out.json"""
import sys,json,time,re,io,unicodedata
import pyarrow.parquet as pq
from PIL import Image,ImageOps
from vllm import LLM,SamplingParams
sys.path.insert(0,'/content/ocr/src')
from common import score
m,sets,out=sys.argv[1:4]; PR='Transcribe the text in this image exactly as written. It is Hindi (Devanagari) or English, usually handwritten. Reply with only the transcription on one line, no explanation.'
if 'indic-ocr-0.9b' in m: PR='OCR:'
def img(b):
    im=Image.open(io.BytesIO(b)).convert('RGB'); s=96/im.height; im=im.resize((max(28,int(im.width*s)),96),Image.LANCZOS); return ImageOps.expand(im,24,fill=im.resize((1,1)).getpixel((0,0)))
def clean(t):
    t=re.sub(r'(?s)<think>.*?</think>','',t); t=re.sub(r'<[^>]+>',' ',t); return re.sub(r'\s+',' ',t.replace('```','').replace('**','')).strip()
def main():
    kw=dict(quantization=None) if 'w4a16' in m else {}
    t0=time.time(); import torch; bf=torch.cuda.is_bf16_supported(including_emulation=False); llm=LLM(m,enforce_eager=True,dtype='bfloat16' if bf else 'float16',max_model_len=2048,gpu_memory_utilization=float(__import__('os').environ.get('GMU','.88')),limit_mm_per_prompt={'image':1},trust_remote_code=False,max_num_seqs=64,enable_prefix_caching=False); sp=SamplingParams(temperature=0,max_tokens=96,logprobs=1); print('load',round(time.time()-t0),flush=True); R={}
    for s in sets.split(','):
        t=pq.read_table(f'/content/ocr/data/test/{s}.parquet').to_pydict(); t={k:v[:200] for k,v in t.items()}; t0=time.time()
        import base64
        def msg(b): f=io.BytesIO(); img(b).save(f,'PNG'); return [{'role':'user','content':[{'type':'image_url','image_url':{'url':'data:image/png;base64,'+base64.b64encode(f.getvalue()).decode()}},{'type':'text','text':PR}]}]
        try: o=llm.chat([msg(b) for b in t['png']],sp,use_tqdm=False,chat_template_kwargs={'enable_thinking':False})
        except TypeError: o=llm.chat([msg(b) for b in t['png']],sp,use_tqdm=False)
        p=[clean(x.outputs[0].text) for x in o]; c=[(x.outputs[0].cumulative_logprob or 0)/max(1,len(x.outputs[0].token_ids)) for x in o]; q=score(p,t['text']); q['exact']=float(q['exact']); R[s]=dict(score=q,pred=p,conf=c,gt=t['text'],sec=time.time()-t0); print('RESULT',m,s,q,round(len(p)/(time.time()-t0),1),'img/s',flush=True)
    json.dump(R,open(out,'w'),ensure_ascii=False)
if __name__=='__main__': main()
