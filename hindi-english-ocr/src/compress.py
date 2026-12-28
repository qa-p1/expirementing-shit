"""fp32 onnx -> fp16-stored and int8 variants, scored on the same test lines. usage: compress.py PREFIX [cap]"""
import sys,os,random; sys.path.insert(0,'src'); import numpy as np,cv2,onnx,pyarrow.parquet as pq; from concurrent.futures import ThreadPoolExecutor
from onnxruntime.quantization import quantize_static,quantize_dynamic,QuantType,QuantFormat,CalibrationDataReader,CalibrationMethod; from onnxruntime.quantization.shape_inference import quant_pre_process
from shard import Reader; from ourrec import Our; from common import score
p=sys.argv[1]; cap=int(sys.argv[2]) if len(sys.argv)>2 else 150
class C(CalibrationDataReader):
    def __init__(s,n=160):
        r=random.Random(3); F=['mozhi','gnhk','hiw_00','syn_000','iam_tr','wild_b_16','wild_b_10','gnhk','v2_cellt_0','v2_pagehi_0','v2_pageen_0','v2_numt_0']; s.x=[]
        for _ in range(n): q=RS[r.choice(F)]; im=q.img(r.randrange(len(q.t))); w=min(640,im.shape[1]//8*8); im=im[:,:w]; s.x.append({'x':((im.astype(np.float32)/255-.5)/.5)[None,None]})
        s.i=iter([x for x in s.x if x['x'].shape[-1]>=16])
    def get_next(s): return next(s.i,None)
RS={k:Reader(f'data/shards/{k}') for k in ['mozhi','gnhk','hiw_00','syn_000','iam_tr','wild_b_16','wild_b_10','v2_cellt_0','v2_pagehi_0','v2_pageen_0','v2_numt_0']}
quant_pre_process(p+'.onnx',p+'_pre.onnx',skip_symbolic_shape=True); m=onnx.load(p+'_pre.onnx'); last=[n.name for n in m.graph.node if n.op_type in('Softmax',)][-1:]
try:
    from onnxconverter_common import float16; onnx.save(float16.convert_float_to_float16(onnx.load(p+'.onnx'),keep_io_types=True),p+'_fp16.onnx')
except Exception as e: print('fp16 failed',type(e).__name__,str(e)[:100])
def q(name,**k): quantize_static(p+'_pre.onnx',p+name,C(),quant_format=QuantFormat.QDQ,per_channel=True,weight_type=QuantType.QInt8,activation_type=QuantType.QUInt8,**k)
W={i.name:int(np.prod(i.dims)) for i in m.graph.initializer}; tiny=[n.name for n in m.graph.node if n.op_type in('Conv','MatMul','Gemm') and sum(W.get(i,0) for i in n.input)<20000]   # small layers cost almost no space but most of the accuracy
q('_int8.onnx',calibrate_method=CalibrationMethod.MinMax,op_types_to_quantize=['Conv','MatMul','Gemm'],nodes_to_exclude=last+tiny,extra_options=dict(CalibMovingAverage=True))
T={s:pq.read_table(f'data/test/{s}.parquet').to_pydict() for s in('hand_hi_wild','print_hi_word','hand_en_wild')}
for v in('','_fp16','_int8'):
    f=p+v+'.onnx'
    if not os.path.exists(f): continue
    if v and not os.path.exists(p+v+'.chars.txt'): open(p+v+'.chars.txt','w',encoding='utf8').write(open(p+'.chars.txt',encoding='utf8').read())
    r=Our(f,1); o=[]
    with ThreadPoolExecutor(4) as e:
        for s,t in T.items(): g=list(e.map(lambda b:r(cv2.imdecode(np.frombuffer(b,np.uint8),0))[0],t['png'][:cap])); z=score(g,t['text'][:cap]); o.append(f"{s} {z['CER']}/{float(z['exact'])}")
    print(f'{v or "fp32":6} {os.path.getsize(f)/1e6:.2f} MB ',' | '.join(o),flush=True)
